from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .common import LuminaV


# Unambiguous multi-character substrings excluded from decoupled weight decay.
VISION_NO_DECAY_KEYWORDS: Tuple[str, ...] = (
    "bias",
    "rmsnorm",
    "groupnorm",
    "ranorm",
    "l1norm",
    "global_response_norm",
    "q_norm",
    "k_norm",
    "qk_norm",
    "layerscale",
    "dynamic_tanh",
    "skipinit",
    "logit_scale",
    "logit_bias",
    "head_scale",
    "cls_token",
    "reg_token",
    "register_token",
    "dist_token",
    "mask_token",
    "pos_embed",
    "positional_embedding",
    "position_embeddings",
    "token_type_embeddings",
    "class_embedding",
    "absolute_pos_embed",
    "relative_position_bias_table",
    "rel_pos",
    "freqs_cis",
    "query_embed",
    "query_pos",
    "level_embed",
    "a_log",
    "dt_bias",
    "d_skip",
    "time_mix",
    "time_decay",
    "time_first",
    "e_score_correction_bias",
    "expert_bias",
)

# Short segment tokens matched only on dot/underscore boundaries (never raw substrings).
VISION_NO_DECAY_SEGMENT_TOKENS = frozenset({"bn", "ln", "grn", "ls", "ls1", "ls2", "dyt", "wpe", "rope"})

# Terminal parameter names excluded when not a linear/conv projection weight.
VISION_NO_DECAY_LEAF_NAMES = frozenset({"gamma", "beta", "alpha", "gain"})

_LINEAR_CONV_MODULE_TYPES: Tuple[type, ...] = (
    nn.Linear,
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)

VISION_NORM_MODULE_TYPES: Tuple[type, ...] = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.LayerNorm,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.LocalResponseNorm,
)
if hasattr(nn, "RMSNorm"):
    VISION_NORM_MODULE_TYPES = VISION_NORM_MODULE_TYPES + (nn.RMSNorm,)

_CUSTOM_NORM_CLASS_NAMES = frozenset(
    {
        "rmsnorm",
        "layernorm",
        "groupnorm",
        "batchnorm",
        "instancenorm",
        "grn",
        "globalresponsenorm",
        "layerscale",
        "dyt",
        "dynamictanh",
    }
)
_CUSTOM_NORM_CLASS_SUFFIXES: Tuple[str, ...] = (
    "norm",
    "norm1d",
    "norm2d",
    "norm3d",
    "layerscale",
    "dynamictanh",
)


# Standalone implementation of Lion Optimizer (Chen et al., NeurIPS 2023, Algorithm 2)
class SimpleLion(torch.optim.Optimizer):

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.8,
                 foreach=True, use_fp32_master=False):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr, betas=betas, weight_decay=weight_decay,
            foreach=foreach, use_fp32_master=use_fp32_master,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            use_master = group.get("use_fp32_master", False)

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("SimpleLion does not support sparse gradients.")

                state = self.state[p]

                if len(state) == 0:
                    stat_dtype = torch.float32 if use_master else p.dtype
                    state["exp_avg"] = torch.zeros_like(
                        p, dtype=stat_dtype, memory_format=torch.preserve_format
                    )
                    if use_master and p.dtype != torch.float32:
                        state["master_param"] = p.detach().float().clone()

                work_p = state.get("master_param", p)
                work_g = grad.to(dtype=work_p.dtype) if grad.dtype != work_p.dtype else grad
                exp_avg = state["exp_avg"]

                # 1. Decoupled weight decay
                if wd != 0.0:
                    work_p.mul_(1.0 - lr * wd)

                # 2. Parameter update: c = beta1 * exp_avg + (1 - beta1) * grad
                update = exp_avg.lerp(work_g, 1.0 - beta1).sign_()
                work_p.add_(update, alpha=-lr)

                # 3. Momentum EMA update: exp_avg = beta2 * exp_avg + (1 - beta2) * grad
                exp_avg.lerp_(work_g, 1.0 - beta2)

                if work_p is not p:
                    p.copy_(work_p)

        return loss


def split_vision_parameter_groups(
    model: nn.Module,
    weight_decay: float = 0.08,
    exclude_embeddings: bool = False,
    extra_proj_types: Tuple[type, ...] = (),
) -> List[Dict[str, Any]]:
    """
    LSE-Methodology v2.0.0 Decoupled Weight Decay Parameter Grouping:
    - Decayed (weight_decay > 0): >= 2D weight matrices and conv kernels (protecting
      nn.Linear, nn.Conv*, and optional extra_proj_types weights from singleton-squeeze
      false exclusions and raw substring collisions such as adaLN_modulation.1.weight).
    - No-Decay (weight_decay = 0.0): 0D/1D tensors, non-linear/conv singleton broadcast
      scales, direct parameters of normalization/scaling modules, positional/register/query
      tables, SSM/MoE decay/bias terms, and recursive model/submodule hooks.
    """
    proj_types = _LINEAR_CONV_MODULE_TYPES + tuple(extra_proj_types)
    norm_param_ids: set[int] = set()
    linear_conv_weight_ids: set[int] = set()
    emb_param_ids: set[int] = set()
    explicit_no_decay_names: set[str] = set()
    keyword_no_decay_set: set[str] = set()

    for mod_name, module in model.named_modules():
        if callable(getattr(module, "no_weight_decay", None)):
            try:
                for k in module.no_weight_decay():
                    full_k = f"{mod_name}.{k}" if mod_name else k
                    explicit_no_decay_names.add(full_k)
                    if not mod_name:
                        explicit_no_decay_names.add(k)
            except Exception:
                pass
        if callable(getattr(module, "no_weight_decay_keywords", None)):
            try:
                for kw in module.no_weight_decay_keywords():
                    keyword_no_decay_set.add(str(kw).lower())
            except Exception:
                pass

        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                emb_param_ids.add(id(p))
            continue
        if isinstance(module, nn.MultiheadAttention):
            for attr in ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"):
                w = getattr(module, attr, None)
                if isinstance(w, nn.Parameter):
                    linear_conv_weight_ids.add(id(w))
            continue
        if isinstance(module, proj_types):
            w = getattr(module, "weight", None)
            if isinstance(w, nn.Parameter):
                linear_conv_weight_ids.add(id(w))
            parametrizations = getattr(module, "parametrizations", None)
            if isinstance(parametrizations, nn.ModuleDict) and "weight" in parametrizations:
                for p in parametrizations["weight"].parameters():
                    if isinstance(p, nn.Parameter):
                        linear_conv_weight_ids.add(id(p))
            continue
        cls_name = type(module).__name__.lower()
        if (
            isinstance(module, VISION_NORM_MODULE_TYPES)
            or cls_name in _CUSTOM_NORM_CLASS_NAMES
            or cls_name.endswith(_CUSTOM_NORM_CLASS_SUFFIXES)
        ):
            for p in module.parameters(recurse=False):
                norm_param_ids.add(id(p))

    keyword_no_decay: Tuple[str, ...] = tuple(sorted(keyword_no_decay_set))

    substrings = VISION_NO_DECAY_KEYWORDS
    seg_tokens = set(VISION_NO_DECAY_SEGMENT_TOKENS)
    emb_substrings = ("tok_embeddings", "embed_tokens", "word_embeddings")

    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        pid = id(param)
        is_proj_weight = pid in linear_conv_weight_ids
        lower_name = name.lower()
        leaf_name = lower_name.rsplit(".", 1)[-1]
        raw_segments = set(lower_name.replace(".", "_").split("_"))
        stripped_segments = {seg.rstrip("0123456789") for seg in raw_segments}
        all_segments = raw_segments | stripped_segments
        token_hit = bool(all_segments & seg_tokens)
        is_emb_excluded = bool(
            exclude_embeddings
            and (
                pid in emb_param_ids
                or "wte" in all_segments
                or any(kw in lower_name for kw in emb_substrings)
            )
        )
        is_no_decay = (
            is_emb_excluded
            or param.ndim <= 1
            or (not is_proj_weight and param.squeeze().ndim <= 1)
            or bool(getattr(param, "_no_weight_decay", False))
            or bool(getattr(param, "no_weight_decay", False))
            or name in explicit_no_decay_names
            or pid in norm_param_ids
            or (
                not is_proj_weight
                and (
                    name == "D"
                    or name.endswith(".D")
                    or token_hit
                    or leaf_name in VISION_NO_DECAY_LEAF_NAMES
                    or any(kw in lower_name for kw in substrings)
                )
            )
            or any(kw in lower_name for kw in keyword_no_decay)
        )
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


# Domain-agnostic alias (split_vision_parameter_groups retained for v1.x compatibility).
split_parameter_groups = split_vision_parameter_groups


class FP32MasterOptimizerWrapper:
    """
    Maintains an explicit float32 master parameter copy for AdamW_FP32_Master and Lion_FP32_Master
    while keeping model forward/backward passes in torch.bfloat16.
    """

    def __init__(
        self,
        model_param_groups: List[Dict[str, Any]],
        base_optimizer_cls: type,
        **optim_kwargs: Any,
    ) -> None:
        self.model_groups: List[Dict[str, Any]] = []
        master_groups: List[Dict[str, Any]] = []
        self._model_to_master: List[Tuple[nn.Parameter, nn.Parameter]] = []

        for grp in model_param_groups:
            m_params: List[nn.Parameter] = []
            for p in grp["params"]:
                p_master = nn.Parameter(p.detach().to(dtype=torch.float32).clone())
                m_params.append(p_master)
                self._model_to_master.append((p, p_master))
            master_grp = {k: v for k, v in grp.items() if k != "params"}
            master_grp["params"] = m_params
            master_groups.append(master_grp)
            self.model_groups.append(grp)

        self.base_optimizer = base_optimizer_cls(master_groups, **optim_kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.state = self.base_optimizer.state

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p, p_master in self._model_to_master:
            if set_to_none:
                p.grad = None
                p_master.grad = None
            else:
                if p.grad is not None:
                    p.grad.zero_()
                if p_master.grad is not None:
                    p_master.grad.zero_()

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        for p, p_master in self._model_to_master:
            if p.grad is not None:
                p_master.grad = p.grad.detach().to(dtype=torch.float32)
            else:
                p_master.grad = None

        loss = self.base_optimizer.step(closure)

        for p, p_master in self._model_to_master:
            p.copy_(p_master.to(dtype=p.dtype))

        return loss

    def state_dict(self) -> Dict[str, Any]:
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.base_optimizer.load_state_dict(state_dict)


VEVAL_CONTENDER_NAMES: Tuple[str, ...] = (
    "LuminaV_Buffer2_Dual",
    "LuminaV_Buffer1_TDCLM",
    "LuminaV_T2_Triangle",
    "LuminaV_T1_Triangle",
    "AdamW_Native_BF16",
    "AdamW_FP32_Master",
    "Lion_Native_BF16",
    "Lion_FP32_Master",
)


def build_veval_optimizer(
    contender_name: str,
    model: nn.Module,
    lr: float,
    weight_decay: Optional[float] = None,
    track: str = "V-A",
) -> Any:
    """
    Instantiate one of the 8 LSE-Methodology V-Eval optimizer contenders with
    decoupled weight decay vision parameter grouping.
    """
    is_finetune = track.upper().startswith("V-B")
    sig_params = inspect.signature(LuminaV.__init__).parameters
    extra_kwargs: Dict[str, Any] = {}
    for k, v in (("fuse_tensors", True), ("bucket_cap_mb", 500.0), ("prewarm_jit", True)):
        if k in sig_params:
            extra_kwargs[k] = v

    default_cand_wd = 0.05 if is_finetune else 0.08

    if contender_name == "LuminaV_Buffer2_Dual":
        wd = default_cand_wd if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        return LuminaV(
            param_groups,
            lr=lr,
            buffer=2,
            tau=0.8,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=wd,
            bound=True,
            bound_type="coordinate",
            bound_ratio=0.05,
            master_weights="none",
            stochastic_rounding=True,
            fused_single_pass=True,
            **extra_kwargs,
        )

    if contender_name == "LuminaV_Buffer1_TDCLM":
        wd = default_cand_wd if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        return LuminaV(
            param_groups,
            lr=lr,
            buffer=1,
            lam=0.3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=wd,
            bound=True,
            bound_type="coordinate",
            bound_ratio=0.05,
            master_weights="none",
            stochastic_rounding=True,
            fused_single_pass=True,
            **extra_kwargs,
        )

    if contender_name == "LuminaV_T2_Triangle":
        wd = default_cand_wd if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        return LuminaV(
            param_groups,
            lr=lr,
            buffer="T2",
            tau=0.8,
            lam=0.3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=wd,
            bound=True,
            bound_type="coordinate",
            bound_ratio=0.05,
            master_weights="none",
            stochastic_rounding=True,
            fused_single_pass=True,
            **extra_kwargs,
        )

    if contender_name == "LuminaV_T1_Triangle":
        wd = default_cand_wd if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        return LuminaV(
            param_groups,
            lr=lr,
            buffer="T1",
            lam=0.3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=wd,
            bound=True,
            bound_type="coordinate",
            bound_ratio=0.05,
            master_weights="none",
            stochastic_rounding=True,
            fused_single_pass=True,
            **extra_kwargs,
        )

    if contender_name in ("AdamW_Native_BF16", "AdamW_FP32_Master"):
        wd = default_cand_wd if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        use_fused = torch.cuda.is_available() and all(p.is_cuda for p in model.parameters())
        adamw_kwargs: Dict[str, Any] = dict(
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=wd,
        )
        if use_fused:
            adamw_kwargs["fused"] = True
        if contender_name == "AdamW_Native_BF16":
            return torch.optim.AdamW(param_groups, **adamw_kwargs)
        return FP32MasterOptimizerWrapper(param_groups, torch.optim.AdamW, **adamw_kwargs)

    if contender_name in ("Lion_Native_BF16", "Lion_FP32_Master"):
        # Align effective per-step shrinkage lr * wd with AdamW across pretraining and transfer.
        wd = (0.1667 if is_finetune else 0.8) if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        lion_kwargs = dict(lr=lr, betas=(0.9, 0.99), weight_decay=wd)
        if contender_name == "Lion_Native_BF16":
            return SimpleLion(param_groups, **lion_kwargs)
        return FP32MasterOptimizerWrapper(param_groups, SimpleLion, **lion_kwargs)

    raise ValueError(f"Unknown V-Eval optimizer contender: {contender_name}")
