from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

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
    def step(self, closure=None):  # type: ignore[override]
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
        no_wd_fn = getattr(module, "no_weight_decay", None)
        if callable(no_wd_fn):
            try:
                for k in no_wd_fn():  # type: ignore[union-attr]
                    full_k = f"{mod_name}.{k}" if mod_name else k
                    explicit_no_decay_names.add(full_k)
                    if not mod_name:
                        explicit_no_decay_names.add(k)
            except Exception:
                pass
        no_wd_kw_fn = getattr(module, "no_weight_decay_keywords", None)
        if callable(no_wd_kw_fn):
            try:
                for kw in no_wd_kw_fn():  # type: ignore[union-attr]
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


def _bf16_stochastic_round(
    x_f32: Tensor,
    seed: int,
    step: int,
    weyl_mult: int = 0x9E3779B9,
) -> Tensor:
    """
    Deterministic counter-based IEEE-754 float32 -> bfloat16 stochastic rounding.
    Avoids mutating the global PyTorch RNG so paired-seed data/augmentation order
    stays identical across optimizer contenders.
    """
    flat = x_f32.detach().to(dtype=torch.float32).contiguous().view(-1)
    n = flat.numel()
    if n == 0:
        return x_f32.to(dtype=torch.bfloat16)
    idx = torch.arange(n, device=flat.device, dtype=torch.int64)
    z = (idx + int(seed) - 1640531527).to(torch.int32)
    z = (((z ^ ((z >> 16) & 0xFFFF)).to(torch.int64) * 0x85EB5A6B) & 0xFFFFFFFF).to(torch.int32)
    z = (((z ^ ((z >> 13) & 0x7FFFF)).to(torch.int64) * 0xC2B2AE35) & 0xFFFFFFFF).to(torch.int32)
    h = (z ^ ((z >> 16) & 0xFFFF)).to(torch.int64)
    step_mix = (int(step) * int(weyl_mult)) & 0xFFFFFFFF
    noise = (((h + step_mix) & 0xFFFFFFFF) >> 16).to(torch.int32) & 0xFFFF

    bits = flat.view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    sign_bit = bits & (-2147483648)
    rounded_abs = torch.clamp_max((abs_bits + noise) & (~0xFFFF), 0x7F7F0000)
    out_bits = torch.where(is_nan, (bits | 0x00400000) & (~0xFFFF), sign_bit | rounded_abs)
    return out_bits.view(torch.float32).to(dtype=torch.bfloat16).view_as(x_f32)


def _tensor_sr_seed(base_seed: int, g_idx: int, p_idx: int) -> int:
    # Mix group and parameter indices via Murmur-style avalanche to avoid index shift collisions.
    mixed = (
        int(base_seed)
        ^ ((int(g_idx) + 1) * 0x45D9F3B)
        ^ ((int(p_idx) + 1) * 0x27D4EB2D)
    ) & 0xFFFFFFFF
    mixed = ((mixed ^ (mixed >> 16)) * 0x85EB5A6B) & 0xFFFFFFFF
    mixed = ((mixed ^ (mixed >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return (mixed ^ (mixed >> 16)) & 0x7FFFFFFF


def _write_back_param(
    dst: Tensor,
    src_f32: Tensor,
    use_sr: bool,
    seed: int,
    step: int,
    weyl_mult: int = 0x9E3779B9,
) -> None:
    if use_sr and dst.dtype == torch.bfloat16:
        dst.copy_(_bf16_stochastic_round(src_f32, seed=seed, step=step, weyl_mult=weyl_mult))
    else:
        dst.copy_(src_f32.to(dtype=dst.dtype))


class AdamWBF16SR(torch.optim.Optimizer):
    """
    Mandatory LSE-Methodology v2.0.0 ablation baseline isolating BF16 stochastic rounding
    from candidate update rules (4 B/p optimizer state in p.dtype, no FP32 master weights).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.08,
        sr_seed: int = 1337,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            sr_seed=int(sr_seed),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            base_seed = int(group.get("sr_seed", 1337))

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamWBF16SR does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                state["step"] += 1
                step_num = int(state["step"])
                tensor_seed = _tensor_sr_seed(base_seed, g_idx, p_idx)

                g_f32 = grad.detach().float()
                m_f32 = state["exp_avg"].float().mul_(beta1).add_(g_f32, alpha=1.0 - beta1)
                v_f32 = state["exp_avg_sq"].float().mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)

                bc1 = 1.0 - (beta1**step_num)
                bc2 = 1.0 - (beta2**step_num)
                step_size = lr / bc1
                denom = (v_f32.clamp_min(0.0).sqrt() / math.sqrt(bc2)).add_(eps)

                p_f32 = p.detach().float()
                if wd != 0.0:
                    p_f32.mul_(1.0 - lr * wd)
                p_f32.addcdiv_(m_f32, denom, value=-step_size)

                _write_back_param(state["exp_avg"], m_f32, True, (tensor_seed + 0x2A6D365B) & 0x7FFFFFFF, step_num, 0x6A09E667)
                _write_back_param(state["exp_avg_sq"], v_f32, True, (tensor_seed + 0x55555555) & 0x7FFFFFFF, step_num, 0xBB67AE85)
                _write_back_param(p, p_f32, True, tensor_seed, step_num, 0x9E3779B9)

        return loss


class CautiousAdamW(torch.optim.Optimizer):
    """
    Mandatory LSE-Methodology v2.0.0 ablation baseline isolating sign-aligned cautious
    masking (Liang et al., ICLR 2026) from candidate update rules. Defaults to p.dtype
    states without stochastic rounding (stochastic_rounding=False) to isolate cautious
    masking against AdamW_Native_BF16.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.08,
        cautious_clamp_min: float = 0.5,
        stochastic_rounding: bool = False,
        sr_seed: int = 1337,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not (0.0 < cautious_clamp_min <= 1.0):
            raise ValueError(f"Invalid cautious_clamp_min: {cautious_clamp_min}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            cautious_clamp_min=float(cautious_clamp_min),
            stochastic_rounding=bool(stochastic_rounding),
            sr_seed=int(sr_seed),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            clamp_min = float(group["cautious_clamp_min"])
            use_sr = bool(group.get("stochastic_rounding", False))
            base_seed = int(group.get("sr_seed", 1337))

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("CautiousAdamW does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                state["step"] += 1
                step_num = int(state["step"])
                tensor_seed = _tensor_sr_seed(base_seed, g_idx, p_idx)

                g_f32 = grad.detach().float()
                m_f32 = state["exp_avg"].float().mul_(beta1).add_(g_f32, alpha=1.0 - beta1)
                v_f32 = state["exp_avg_sq"].float().mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)

                bc1 = 1.0 - (beta1**step_num)
                bc2 = 1.0 - (beta2**step_num)
                denom = (v_f32.clamp_min(0.0).sqrt() / math.sqrt(bc2)).add_(eps)
                update = (m_f32 / bc1) / denom

                mask = (update * g_f32 > 0.0).to(dtype=torch.float32)
                active_frac = float(mask.mean().item()) if mask.numel() > 0 else 1.0
                scale = 1.0 / max(min(active_frac, 1.0), clamp_min)
                cautious_update = update.mul_(mask).mul_(scale)

                p_f32 = p.detach().float()
                if wd != 0.0:
                    p_f32.mul_(1.0 - lr * wd)
                p_f32.add_(cautious_update, alpha=-lr)

                _write_back_param(state["exp_avg"], m_f32, use_sr, (tensor_seed + 0x2A6D365B) & 0x7FFFFFFF, step_num, 0x6A09E667)
                _write_back_param(state["exp_avg_sq"], v_f32, use_sr, (tensor_seed + 0x55555555) & 0x7FFFFFFF, step_num, 0xBB67AE85)
                _write_back_param(p, p_f32, use_sr, tensor_seed, step_num, 0x9E3779B9)

        return loss


class FP32MasterOptimizerWrapper:
    """
    Maintains an explicit float32 master parameter copy for AdamW_FP32_Master and Lion_FP32_Master
    while keeping model forward/backward passes in low precision (bfloat16 or float16).
    Call sync_grads_to_master() before scaler.unscale_(opt) / scaler.step(opt) when using
    torch.amp.GradScaler, and use state_dict() / load_state_dict() to persist FP32 master weights.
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
        self._grads_synced: bool = False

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
        self._synced_grad_tokens: Optional[List[Optional[Tuple[int, int]]]] = None

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        return self.base_optimizer.param_groups

    @property
    def state(self) -> Dict[Any, Any]:
        return self.base_optimizer.state

    def _current_grad_tokens(self) -> List[Optional[Tuple[int, int]]]:
        return [
            (id(p.grad), int(p.grad._version)) if p.grad is not None else None
            for p, _ in self._model_to_master
        ]

    @torch.no_grad()
    def sync_grads_to_master(self) -> None:
        """Copies model parameter gradients to float32 master parameters for GradScaler or step."""
        for p, p_master in self._model_to_master:
            if p.grad is not None:
                p_master.grad = p.grad.detach().to(dtype=torch.float32)
            else:
                p_master.grad = None
        self._grads_synced = True
        self._synced_grad_tokens = self._current_grad_tokens()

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
        self._grads_synced = False
        self._synced_grad_tokens = None

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        if (not self._grads_synced) or (self._synced_grad_tokens != self._current_grad_tokens()):
            self.sync_grads_to_master()

        loss = self.base_optimizer.step(closure)
        self._grads_synced = False
        self._synced_grad_tokens = None

        for p, p_master in self._model_to_master:
            p.copy_(p_master.to(dtype=p.dtype))

        return loss

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_optimizer": self.base_optimizer.state_dict(),
            "master_params": [p_master.detach().cpu().clone() for _, p_master in self._model_to_master],
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if "base_optimizer" in state_dict:
            self.base_optimizer.load_state_dict(state_dict["base_optimizer"])
            saved_masters = state_dict.get("master_params")
            if saved_masters is not None:
                if len(saved_masters) != len(self._model_to_master):
                    raise ValueError(
                        f"Expected {len(self._model_to_master)} master_params tensors, "
                        f"got {len(saved_masters)}."
                    )
                for (p, p_master), saved in zip(self._model_to_master, saved_masters):
                    p_master.copy_(saved.to(device=p_master.device, dtype=torch.float32))
                    p.copy_(p_master.to(dtype=p.dtype))
        else:
            self.base_optimizer.load_state_dict(state_dict)
        self._grads_synced = False
        self._synced_grad_tokens = None


VEVAL_CONTENDER_NAMES: Tuple[str, ...] = (
    "LuminaV_Buffer2_Dual",
    "LuminaV_Buffer1_TDCLM",
    "LuminaV_T2_Triangle",
    "LuminaV_T1_Triangle",
    "AdamW_Native_BF16",
    "AdamW_FP32_Master",
    "AdamW_BF16_SR",
    "Cautious_AdamW_BF16",
    "Lion_Native_BF16",
    "Lion_FP32_Master",
)


def build_veval_optimizer(
    contender_name: str,
    model: nn.Module,
    lr: float,
    weight_decay: Optional[float] = None,
    track: str = "V-A",
    task_code: Optional[str] = None,
) -> Any:
    """
    Instantiate one of the LSE-Methodology v2.0.0 V-Eval optimizer contenders (including
    mandatory AdamW_BF16_SR and Cautious_AdamW_BF16 ablation baselines) with decoupled
    weight decay parameter grouping. Defaults weight_decay to 0.0 for V-A5 (SiT-S/2).
    """
    is_finetune = track.upper().startswith("V-B")
    is_sit_task = (task_code is not None) and (task_code.upper() in ("V-A5", "P8.5"))
    sig_params = inspect.signature(LuminaV.__init__).parameters
    extra_kwargs: Dict[str, Any] = {}
    for k, v in (("fuse_tensors", True), ("bucket_cap_mb", 500.0), ("prewarm_jit", True)):
        if k in sig_params:
            extra_kwargs[k] = v

    if is_sit_task:
        default_cand_wd = 0.0
    else:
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
            buffer="t2",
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
            buffer="t1",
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

    if contender_name == "AdamW_BF16_SR":
        wd = default_cand_wd if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        return AdamWBF16SR(
            param_groups,
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=wd,
        )

    if contender_name == "Cautious_AdamW_BF16":
        wd = default_cand_wd if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        return CautiousAdamW(
            param_groups,
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=wd,
            cautious_clamp_min=0.5,
            stochastic_rounding=False,
        )

    if contender_name in ("Lion_Native_BF16", "Lion_FP32_Master"):
        # Align effective per-step shrinkage lr * wd with AdamW across pretraining and transfer.
        default_lion_wd = 0.0 if is_sit_task else (0.1667 if is_finetune else 0.8)
        wd = default_lion_wd if weight_decay is None else weight_decay
        param_groups = split_vision_parameter_groups(model, weight_decay=wd)
        lion_kwargs: Dict[str, Any] = dict(lr=lr, betas=(0.9, 0.99), weight_decay=wd)
        if contender_name == "Lion_Native_BF16":
            return SimpleLion(param_groups, **lion_kwargs)
        return FP32MasterOptimizerWrapper(param_groups, SimpleLion, **lion_kwargs)

    raise ValueError(f"Unknown V-Eval optimizer contender: {contender_name}")
