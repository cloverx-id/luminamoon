from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .common import LuminaV


VISION_NO_DECAY_KEYWORDS: Tuple[str, ...] = (
    "bias",
    "bn",
    "norm",
    "ln",
    "rmsnorm",
    "groupnorm",
    "grn",
    "global_response_norm",
    "q_norm",
    "k_norm",
    "qk_norm",
    "layerscale",
    "ls1",
    "ls2",
    "gamma",
    "beta",
    "dyt",
    "dynamic_tanh",
    "alpha",
    "gain",
    "skipinit",
    "cls_token",
    "reg_token",
    "register_token",
    "dist_token",
    "mask_token",
    "pos_embed",
    "absolute_pos_embed",
    "relative_position_bias_table",
    "rel_pos",
    "rope",
    "freqs_cis",
    "query_embed",
    "query_pos",
    "level_embed",
    "a_log",
    "dt_bias",
    "d_skip",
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

_CUSTOM_NORM_CLASS_KEYWORDS: Tuple[str, ...] = (
    "norm",
    "rmsnorm",
    "grn",
    "layerscale",
    "dyt",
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
) -> List[Dict[str, Any]]:
    """
    LSO-Eval Decoupled Weight Decay Parameter Grouping (Vision, Multimodal & Hybrid LLM/SSM):
    - Decayed (weight_decay > 0): All >= 2D weight matrices and conv kernels with param.squeeze().ndim >= 2
      (nn.Conv2d, nn.Linear, QKV/MLP projections, vocabulary embeddings unless in model.no_weight_decay()).
    - No-Decay (weight_decay = 0.0):
      (a) All 0D/1D tensors (param.ndim <= 1) and singleton-broadcasted 1D channel/token vectors
          (param.squeeze().ndim <= 1, e.g., (1, 1, 1, C) GRN in ConvNeXt-V2 or (1, 1, D) single tokens),
      (b) Normalization and normalization-free scaling layers (BatchNorm, SyncBatchNorm, LayerNorm,
          RMSNorm, QK-Norm q_norm/k_norm, GroupNorm, InstanceNorm, LocalResponseNorm, GRN,
          LayerScale gamma/ls1/ls2, Dynamic Tanh DyT alpha, NF-Net skipinit/gain),
      (c) Multi-dimensional positional, register, and query tables (cls_token, reg_token/register_token,
          dist_token, mask_token, pos_embed, relative_position_bias_table, query_embed/query_pos),
      (d) Hybrid LLM / State-Space Model (SSM / GatedDeltaNet / Mamba-2) recurrent parameters
          (A_log, dt_bias, skip connection D) and framework hooks (model.no_weight_decay(), _no_weight_decay).
    """
    norm_param_ids: set[int] = set()
    for module in model.modules():
        cls_name = type(module).__name__.lower()
        if isinstance(module, VISION_NORM_MODULE_TYPES) or any(
            kw in cls_name for kw in _CUSTOM_NORM_CLASS_KEYWORDS
        ):
            for p in module.parameters(recurse=False):
                norm_param_ids.add(id(p))

    explicit_no_decay_names: set[str] = set()
    if hasattr(model, "no_weight_decay") and callable(model.no_weight_decay):
        try:
            explicit_no_decay_names = set(model.no_weight_decay())
        except Exception:
            explicit_no_decay_names = set()

    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        lower_name = name.lower()
        is_no_decay = (
            param.ndim <= 1
            or param.squeeze().ndim <= 1
            or bool(getattr(param, "_no_weight_decay", False))
            or name in explicit_no_decay_names
            or id(param) in norm_param_ids
            or name == "D"
            or name.endswith(".D")
            or any(kw in lower_name for kw in VISION_NO_DECAY_KEYWORDS)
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
    Instantiate one of the 8 LSO-Eval V-Eval optimizer contenders with
    decoupled weight decay vision parameter grouping.
    """
    is_finetune = track.upper().startswith("V-B")
    sig_params = inspect.signature(LuminaV.__init__).parameters
    extra_kwargs: Dict[str, Any] = {}
    for k, v in (("fuse_tensors", True), ("bucket_cap_mb", 500.0), ("prewarm_jit", True)):
        if k in sig_params:
            extra_kwargs[k] = v

    if contender_name == "LuminaV_Buffer2_Dual":
        wd = 0.08 if weight_decay is None else weight_decay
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
        wd = 0.08 if weight_decay is None else weight_decay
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
        wd = 0.08 if weight_decay is None else weight_decay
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
        wd = 0.08 if weight_decay is None else weight_decay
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
        wd = (0.05 if is_finetune else 0.08) if weight_decay is None else weight_decay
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
        # LSO-Eval v1.1.1: vision betas=(0.9, 0.99) and weight decay parity wd=0.8
        wd = 0.8 if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        lion_kwargs = dict(lr=lr, betas=(0.9, 0.99), weight_decay=wd)
        if contender_name == "Lion_Native_BF16":
            return SimpleLion(param_groups, **lion_kwargs)
        return FP32MasterOptimizerWrapper(param_groups, SimpleLion, **lion_kwargs)

    raise ValueError(f"Unknown V-Eval optimizer contender: {contender_name}")
