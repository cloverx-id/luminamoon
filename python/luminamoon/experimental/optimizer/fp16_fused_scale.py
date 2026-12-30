"""Experimental FP16 fused-grad-scale optimizer (``LuminaVFP16FusedExperimental``).

Unifies two 6-byte/parameter training workflows (FP16 weights + Bitwise-BF16 optimizer states,
zero FP32 master weights) without modifying stable ``LuminaV``:

1. **Pure FP16 (sm_70 / sm_75, e.g. Tesla T4 / V100)**: ``model.half()`` +
   ``LuminaVFP16FusedExperimental`` + ``FusedFP16GradScaler``.
2. **FP16 Weights + BF16 Autocast (sm_80+, e.g. A100 / H100 / RTX 4090)**: ``model.half()`` +
   ``torch.amp.autocast("cuda", dtype=torch.bfloat16)`` + ``LuminaVFP16FusedExperimental`` +
   ``FusedFP16GradScaler`` (BF16's 8-bit exponent reduces forward activation overflow risk
   relative to FP16, while FP16's 10-bit mantissa preserves finer weight updates than BF16).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, Literal, Optional, Tuple, Union

import torch
from torch import Tensor
from torch.optim import Optimizer

from luminamoon.optimizer.state import convert_torch_state_buffer

from .._warnings import warn_experimental
from ._fp16_fused_kernels import (
    is_triton_fp16_fused_scale_available,
    launch_triton_fp16_fused_scale_step,
    step_eager_fp16_fused_scale,
)
from .fp16_scaler import FusedFP16GradScaler, _as_finite_float, _validate_grad_scale

MasterWeightsMode = Literal["none", "semi", "full"]
VarianceType = Literal["rtv", "standard"]

__all__ = ["FusedFP16GradScaler", "LuminaVFP16FusedExperimental", "MasterWeightsMode", "VarianceType"]


def _validate_group(group: Dict[str, Any]) -> None:
    if _as_finite_float(group["lr"], "lr") < 0.0:
        raise ValueError(f"Invalid learning rate: {group['lr']}")
    betas = group["betas"]
    if len(betas) != 2:
        raise ValueError(f"Invalid betas: {betas}")
    b1 = _as_finite_float(betas[0], "betas[0]")
    b2 = _as_finite_float(betas[1], "betas[1]")
    if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
        raise ValueError(f"Invalid betas: {betas}")
    if _as_finite_float(group["eps"], "eps") <= 0.0:
        raise ValueError(f"Invalid eps: {group['eps']}")
    if _as_finite_float(group["weight_decay"], "weight_decay") < 0.0:
        raise ValueError(f"Invalid weight_decay: {group['weight_decay']}")
    if _as_finite_float(group["bound_ratio"], "bound_ratio") < 0.0:
        raise ValueError(f"Invalid bound_ratio: {group['bound_ratio']}")
    if _as_finite_float(group["bound_floor"], "bound_floor") <= 0.0:
        raise ValueError(f"Invalid bound_floor: {group['bound_floor']}")
    vt = str(group["variance_type"]).strip().lower()
    if vt not in ("rtv", "standard"):
        raise ValueError(f"variance_type must be 'rtv' or 'standard', got {group['variance_type']!r}.")
    group["variance_type"] = vt
    if _as_finite_float(group["variance_temper"], "variance_temper") < 0.0:
        raise ValueError(f"Invalid variance_temper: {group['variance_temper']}")
    if _as_finite_float(group["tau"], "tau") <= 0.0:
        raise ValueError(f"Invalid tau: {group['tau']}")
    ema_b = _as_finite_float(group["cautious_ema_beta"], "cautious_ema_beta")
    if not (0.0 <= ema_b < 1.0):
        raise ValueError(f"cautious_ema_beta must be in [0, 1), got {ema_b}.")
    c_min = _as_finite_float(group["cautious_clamp_min"], "cautious_clamp_min")
    if not (0.0 < c_min <= 1.0):
        raise ValueError(f"cautious_clamp_min must be in (0, 1], got {c_min}.")
    mw = str(group["master_weights"]).strip().lower()
    if mw not in ("none", "semi", "full"):
        raise ValueError(f"master_weights must be 'none', 'semi', or 'full', got {group['master_weights']!r}.")
    group["master_weights"] = mw
    cap_r = group.get("fp16_b_safe_ratio")
    cap_f = group.get("fp16_b_safe_floor")
    if (cap_r is None) != (cap_f is None):
        raise ValueError("fp16_b_safe_ratio and fp16_b_safe_floor must either both be None or both be positive floats.")
    if cap_r is not None and cap_f is not None:
        if _as_finite_float(cap_r, "fp16_b_safe_ratio") <= 0.0 or _as_finite_float(cap_f, "fp16_b_safe_floor") <= 0.0:
            raise ValueError("fp16_b_safe_ratio and fp16_b_safe_floor must be positive and finite.")


def _target_state_dtype(p_dtype: torch.dtype, master_weights: str) -> torch.dtype:
    if master_weights == "full" or p_dtype == torch.float32:
        return torch.float32
    return p_dtype


class LuminaVFP16FusedExperimental(Optimizer):
    """Experimental LuminaV variant with fused FP32-register ``grad_scale`` and unlocked FP16 bounds.

    Preserves Bitwise-BF16 state promotion (6 bytes/param total for FP16 weights + ``m`` + ``v``)
    and dispatches to a fused Triton CUDA kernel when available, with a numerically matched eager
    PyTorch fallback on CPU or non-contiguous tensors.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 8e-2,
        *,
        bound: bool = True,
        bound_ratio: float = 0.05,
        bound_floor: float = 1e-2,
        variance_type: VarianceType = "rtv",
        variance_temper: float = 3.0,
        tau: float = 0.8,
        cautious: bool = True,
        cautious_ema_beta: float = 0.80,
        cautious_clamp_min: float = 0.5,
        cautious_weight_decay: bool = False,
        master_weights: MasterWeightsMode = "none",
        fp16_b_safe_ratio: Optional[float] = None,
        fp16_b_safe_floor: Optional[float] = None,
        stochastic_rounding: bool = True,
        seed: int = 1337,
        warn: bool = True,
    ) -> None:
        warn_experimental("luminamoon.experimental.optimizer.LuminaVFP16FusedExperimental", warn=warn, stacklevel=3)
        defaults: Dict[str, Any] = dict(
            lr=_as_finite_float(lr, "lr"),
            betas=(_as_finite_float(betas[0], "betas[0]"), _as_finite_float(betas[1], "betas[1]")),
            eps=_as_finite_float(eps, "eps"),
            weight_decay=_as_finite_float(weight_decay, "weight_decay"),
            bound=bool(bound),
            bound_ratio=_as_finite_float(bound_ratio, "bound_ratio"),
            bound_floor=_as_finite_float(bound_floor, "bound_floor"),
            variance_type=variance_type,
            variance_temper=_as_finite_float(variance_temper, "variance_temper"),
            tau=_as_finite_float(tau, "tau"),
            cautious=bool(cautious),
            cautious_ema_beta=_as_finite_float(cautious_ema_beta, "cautious_ema_beta"),
            cautious_clamp_min=_as_finite_float(cautious_clamp_min, "cautious_clamp_min"),
            cautious_weight_decay=bool(cautious_weight_decay),
            master_weights=master_weights,
            fp16_b_safe_ratio=None if fp16_b_safe_ratio is None else _as_finite_float(fp16_b_safe_ratio, "fp16_b_safe_ratio"),
            fp16_b_safe_floor=None if fp16_b_safe_floor is None else _as_finite_float(fp16_b_safe_floor, "fp16_b_safe_floor"),
            stochastic_rounding=bool(stochastic_rounding),
            seed=int(seed),
        )
        _validate_group(defaults)
        super().__init__(params, defaults)

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        merged = {**self.defaults, **param_group}
        _validate_group(merged)
        super().add_param_group(param_group)

    def state_dict(self) -> Dict[str, Any]:
        sd = super().state_dict()
        cloned_state: Dict[Any, Any] = {}
        for pid, entry in sd.get("state", {}).items():
            if not isinstance(entry, dict):
                cloned_state[pid] = entry
                continue
            new_entry: Dict[str, Any] = {
                key: (val.detach().clone() if isinstance(val, Tensor) else val)
                for key, val in entry.items()
            }
            m_buf = new_entry.get("exp_avg")
            if isinstance(m_buf, Tensor) and m_buf.dtype == torch.float16:
                new_entry["_fp16_state_format"] = "bf16_bits"
            cloned_state[pid] = new_entry
        sd["state"] = cloned_state
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        raw_states = state_dict.get("state", {})
        param_ids = [pid for grp in state_dict.get("param_groups", []) for pid in grp.get("params", [])]
        params_flat = [p for grp in self.param_groups for p in grp.get("params", [])]
        raw_by_param = {p: raw_states.get(pid, {}) for pid, p in zip(param_ids, params_flat)}

        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for k, v in self.defaults.items():
                group.setdefault(k, v)
            _validate_group(group)
            mw = str(group["master_weights"])
            for p in group["params"]:
                if p not in self.state:
                    continue
                st = self.state[p]
                raw_st = raw_by_param.get(p, {})
                fp16_is_bf16 = (
                    raw_st.get("_fp16_state_format") == "bf16_bits"
                    or st.get("_fp16_state_format") == "bf16_bits"
                    or "scratch" in raw_st
                )
                st.pop("_fp16_state_format", None)
                if isinstance(st.get("step"), Tensor):
                    st["step"] = int(st["step"].item())
                sc = raw_st.get("scratch", st.get("scratch"))
                if isinstance(sc, Tensor) and sc.numel() >= 6:
                    sc32 = sc.to(device=p.device, dtype=torch.float32).contiguous().clone()
                    sc32[:3].zero_()
                    sc32[5].zero_()
                    st["scratch"] = sc32
                else:
                    st["scratch"] = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], device=p.device, dtype=torch.float32)

                if mw == "none" or p.dtype == torch.float32:
                    st.pop("master_param", None)
                else:
                    mp_src = raw_st.get("master_param", st.get("master_param"))
                    st["master_param"] = (
                        mp_src.to(device=p.device, dtype=torch.float32).contiguous().clone()
                        if isinstance(mp_src, Tensor)
                        else p.detach().float().contiguous().clone()
                    )

                target_dt = _target_state_dtype(p.dtype, mw)
                for key in ("exp_avg", "exp_avg_sq"):
                    src = raw_st.get(key, st.get(key))
                    if isinstance(src, Tensor):
                        st[key] = convert_torch_state_buffer(
                            src, p.device, target_dt, fp16_is_bf16_bits=fp16_is_bf16
                        ).detach().clone()
                    else:
                        st[key] = torch.zeros_like(p, dtype=target_dt, memory_format=torch.contiguous_format)

    @torch.no_grad()
    def step(  # type: ignore[override]
        self,
        closure: Optional[Callable[[], float]] = None,
        *,
        grad_scale: Union[float, int, Tensor] = 1.0,
    ) -> Optional[float]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        inv_grad_scale = 1.0 / _validate_grad_scale(grad_scale)
        use_triton_gpu = is_triton_fp16_fused_scale_available()

        param_idx = 0
        for group in self.param_groups:
            _validate_group(group)
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            use_bound = bool(group["bound"])
            bound_ratio = float(group["bound_ratio"])
            bound_floor = float(group["bound_floor"])
            vt = str(group["variance_type"])
            temper = float(group["variance_temper"])
            tau = float(group["tau"])
            cautious = bool(group["cautious"])
            c_ema = float(group["cautious_ema_beta"])
            c_min = float(group["cautious_clamp_min"])
            c_wd = bool(group["cautious_weight_decay"])
            mw = str(group["master_weights"])
            cap_r = group["fp16_b_safe_ratio"]
            cap_f = group["fp16_b_safe_floor"]
            use_sr = bool(group["stochastic_rounding"])
            base_seed = int(group["seed"])

            for p in group["params"]:
                cur_idx = param_idx
                param_idx += 1
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("LuminaVFP16FusedExperimental does not support sparse gradients.")
                if p.numel() == 0:
                    continue

                st = self.state[p]
                target_dt = _target_state_dtype(p.dtype, mw)
                if len(st) == 0:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=target_dt, memory_format=torch.contiguous_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=target_dt, memory_format=torch.contiguous_format)
                    st["scratch"] = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], device=p.device, dtype=torch.float32)
                    if mw != "none" and p.dtype != torch.float32:
                        st["master_param"] = p.detach().float().contiguous().clone()

                step_num = int(st["step"]) + 1
                st["step"] = step_num
                bc1_nes = 1.0 - (beta1 ** (step_num + 1))
                bc2 = max(1.0 - (beta2**step_num), 1e-15)
                c1 = (bc1_nes * tau) / math.sqrt(bc2)
                c2 = eps * bc1_nes * tau
                use_rtv = vt == "rtv" and step_num > 1 and temper > 0.0
                inv_sqrt_bc2_prev = 1.0 / math.sqrt(max(1.0 - (beta2 ** (step_num - 1)), 1e-15)) if use_rtv else 0.0
                p_seed = (base_seed + cur_idx * 10007) & 0x7FFFFFFF

                master_p = st.get("master_param")
                can_triton = (
                    use_triton_gpu
                    and p.is_cuda
                    and p.is_contiguous()
                    and p.grad.is_contiguous()
                    and st["exp_avg"].is_contiguous()
                    and st["exp_avg_sq"].is_contiguous()
                    and (master_p is None or master_p.is_contiguous())
                )
                step_fn = launch_triton_fp16_fused_scale_step if can_triton else step_eager_fp16_fused_scale
                step_fn(
                    p=p, master_p=master_p, grad=p.grad, exp_avg=st["exp_avg"], exp_avg_sq=st["exp_avg_sq"],
                    scratch=st["scratch"], beta1=beta1, beta2=beta2, c1=c1, c2=c2, lr=lr, weight_decay=wd,
                    eps=eps, inv_grad_scale=inv_grad_scale, bound=use_bound, bound_ratio=bound_ratio,
                    bound_floor=bound_floor, fp16_b_safe_ratio=cap_r, fp16_b_safe_floor=cap_f,
                    use_rtv=use_rtv, variance_temper=temper, inv_sqrt_bc2_prev=inv_sqrt_bc2_prev,
                    use_sr=use_sr, cautious=cautious, cautious_ema_beta=c_ema, cautious_clamp_min=c_min,
                    cautious_wd=c_wd, seed=p_seed, step_num=step_num,
                )
        return loss
