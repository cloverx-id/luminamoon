"""Experimental FP16 fused-grad-scale optimizer (``LuminaVFP16FusedExperimental``).

One-way subclass of stable ``luminamoon.optimizer.LuminaV``: reuses the stable
``LuminaV`` validation, buffer modes (``buffer=1``, ``2``, ``"t1"``, ``"t2"``),
``momentum_type``, ``bound_type``, ``fsdp_sync``, and checkpoint infrastructure without
modifying ``luminamoon.optimizer``.

Unifies two low-memory training workflows (4-byte/parameter for single-buffer ``1``/``"t1"``
and 6-byte/parameter for dual-buffer ``2``/``"t2"`` with FP16 weights + Bitwise-BF16
optimizer states and zero FP32 master weights):

1. **Pure FP16 (sm_70 / sm_75, e.g. Tesla T4 / V100)**: ``model.half()`` +
   ``LuminaVFP16FusedExperimental`` + ``FusedFP16GradScaler``.
2. **FP16 Weights + BF16 Autocast (sm_80+, e.g. A100 / H100 / RTX 4090)**: ``model.half()`` +
   ``torch.amp.autocast("cuda", dtype=torch.bfloat16)`` + ``LuminaVFP16FusedExperimental`` +
   ``FusedFP16GradScaler``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, Literal, Optional, Tuple, Union

import torch
from torch import Tensor

from luminamoon.optimizer import LuminaV
from luminamoon.optimizer.autotune import _UNSET
from luminamoon.optimizer.config import (
    BoundType,
    BufferMode,
    ExecutionMode,
    MomentumType,
    validate_and_normalize_group,
)
from luminamoon.optimizer.state import convert_torch_state_buffer, ensure_param_state
from luminamoon.optimizer.validation import _validate_supported_dtype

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


def _validate_experimental_fields(group: Dict[str, Any]) -> None:
    ema_b = group.get("cautious_ema_beta")
    if ema_b is not None:
        ema_val = _as_finite_float(ema_b, "cautious_ema_beta")
        if not (0.0 <= ema_val < 1.0):
            raise ValueError(f"cautious_ema_beta must be in [0, 1), got {ema_val}.")
    c_min = _as_finite_float(group["cautious_clamp_min"], "cautious_clamp_min")
    if not (0.0 < c_min <= 1.0):
        raise ValueError(f"cautious_clamp_min must be in (0, 1], got {c_min}.")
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


def _uses_fused_fp16_kernel(group: Dict[str, Any]) -> bool:
    buf = group.get("buffer", 2)
    buf_norm = buf.strip().lower() if isinstance(buf, str) else buf
    return (
        buf_norm in (2, 1, "t1", "t2")
        and group.get("momentum_type", "standard") in ("standard", "rpm")
        and group.get("bound_type", "coordinate") == "coordinate"
        and not bool(group.get("fsdp_sync", False))
    )


def _is_dual_buffer(buf: Any) -> bool:
    buf_norm = buf.strip().lower() if isinstance(buf, str) else buf
    return buf_norm in (2, "t2")


class LuminaVFP16FusedExperimental(LuminaV):
    """Experimental one-way subclass of stable ``LuminaV`` with fused FP16 ``grad_scale``.

    Inherits stable ``LuminaV`` parameter validation, buffer modes (``1``, ``2``, ``"t1"``,
    ``"t2"``), ``momentum_type``, ``bound_type``, and ``fsdp_sync`` without modifying
    ``luminamoon.optimizer``. Uses the fused FP32-register Triton/eager ``grad_scale`` kernel
    for all four coordinate-bounded buffer modes (``2``, ``1``, ``"t1"``, ``"t2"``) with
    both ``momentum_type="standard"`` and ``momentum_type="rpm"``, and delegates other stable
    ``LuminaV`` modes (such as ``bound_type="radial"`` or ``fsdp_sync=True``) to
    ``LuminaV.step()`` without mutating ``p.grad``.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 8e-2,
        *,
        buffer: BufferMode = 2,
        momentum_type: MomentumType = "standard",
        lam: float = 0.30,
        bound: bool = True,
        bound_type: BoundType = "coordinate",
        bound_ratio: float = 0.05,
        bound_floor: float = 1e-2,
        variance_type: VarianceType = "rtv",
        variance_temper: float = 3.0,
        tau: float = 0.8,
        cautious: bool = True,
        cautious_ema_beta: Optional[float] = None,
        cautious_clamp_min: float = 0.5,
        cautious_weight_decay: bool = False,
        master_weights: MasterWeightsMode = "none",
        fp16_b_safe_ratio: Optional[float] = None,
        fp16_b_safe_floor: Optional[float] = None,
        stochastic_rounding: bool = True,
        execution: ExecutionMode = "auto",
        fused_single_pass: bool = True,
        fuse_tensors: bool = False,
        bucket_cap_mb: Optional[float] = None,
        prewarm_jit: bool = False,
        ema_decay: Optional[Union[float, str]] = "auto",
        fsdp_sync: bool = False,
        seed: int = 1337,
        tuning: Optional[Any] = None,
        warn: bool = True,
    ) -> None:
        warn_experimental("luminamoon.experimental.optimizer.LuminaVFP16FusedExperimental", warn=warn, stacklevel=3)
        exp_fields: Dict[str, Any] = {
            "cautious_ema_beta": None if cautious_ema_beta is None else _as_finite_float(cautious_ema_beta, "cautious_ema_beta"),
            "cautious_clamp_min": _as_finite_float(cautious_clamp_min, "cautious_clamp_min"),
            "fp16_b_safe_ratio": None if fp16_b_safe_ratio is None else _as_finite_float(fp16_b_safe_ratio, "fp16_b_safe_ratio"),
            "fp16_b_safe_floor": None if fp16_b_safe_floor is None else _as_finite_float(fp16_b_safe_floor, "fp16_b_safe_floor"),
        }
        _validate_experimental_fields(exp_fields)
        self._exp_defaults = exp_fields

        super().__init__(
            params,
            lr=_as_finite_float(lr, "lr"),
            betas=(_as_finite_float(betas[0], "betas[0]"), _as_finite_float(betas[1], "betas[1]")),
            eps=_as_finite_float(eps, "eps"),
            weight_decay=_as_finite_float(weight_decay, "weight_decay"),
            cautious_weight_decay=bool(cautious_weight_decay),
            variance_type=variance_type,
            variance_temper=_as_finite_float(variance_temper, "variance_temper"),
            momentum_type=momentum_type,
            tau=_as_finite_float(tau, "tau"),
            lam=_as_finite_float(lam, "lam"),
            cautious=bool(cautious),
            cautious_clamp_min=exp_fields["cautious_clamp_min"],
            buffer=buffer,
            stochastic_rounding=bool(stochastic_rounding),
            bound=bool(bound),
            bound_type=bound_type,
            bound_ratio=_as_finite_float(bound_ratio, "bound_ratio"),
            bound_floor=_as_finite_float(bound_floor, "bound_floor"),
            master_weights=master_weights,
            execution=execution,
            fused_single_pass=bool(fused_single_pass),
            fuse_tensors=bool(fuse_tensors),
            bucket_cap_mb=_UNSET if bucket_cap_mb is None else float(bucket_cap_mb),
            prewarm_jit=bool(prewarm_jit),
            ema_decay=ema_decay,
            fsdp_sync=bool(fsdp_sync),
            seed=int(seed),
            tuning=tuning,
        )
        for k, v in exp_fields.items():
            self.defaults[k] = v

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        exp_defs = getattr(self, "_exp_defaults", {})
        merged = {**self.defaults, **exp_defs, **param_group}
        _validate_experimental_fields(merged)
        super().add_param_group(param_group)
        added = self.param_groups[-1]
        for k, v in exp_defs.items():
            added.setdefault(k, v)
        _validate_experimental_fields(added)

    def state_dict(self, *, to_cpu: bool = False) -> Dict[str, Any]:
        sd = super().state_dict(to_cpu=to_cpu)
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
            validate_and_normalize_group(group)
            _validate_experimental_fields(group)
            if not _uses_fused_fp16_kernel(group):
                continue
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
                    if not bool(group["cautious"]):
                        sc32[3] = 1.0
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
                is_dual = _is_dual_buffer(group.get("buffer", 2))
                state_keys = ("exp_avg", "exp_avg_sq") if is_dual else ("exp_avg",)
                if not is_dual:
                    st.pop("exp_avg_sq", None)
                for key in state_keys:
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

        fused_groups: list[Dict[str, Any]] = []
        delegated_groups: list[Dict[str, Any]] = []
        for group in self.param_groups:
            validate_and_normalize_group(group)
            _validate_experimental_fields(group)
            if _uses_fused_fp16_kernel(group):
                fused_groups.append(group)
            else:
                delegated_groups.append(group)

        if delegated_groups:
            # One-way per-group delegation to stable LuminaV.step() for radial bounds or FSDP2.
            # Swap p.grad with temporary unscaled copies so caller-owned p.grad is never mutated in place.
            orig_groups = self.param_groups
            saved_grads: list[Tuple[Tensor, Tensor]] = []
            try:
                if inv_grad_scale != 1.0:
                    for group in delegated_groups:
                        for p in group["params"]:
                            if p.grad is None or p.numel() == 0:
                                continue
                            if p.grad.is_sparse:
                                raise RuntimeError("LuminaVFP16FusedExperimental does not support sparse gradients.")
                            saved_grads.append((p, p.grad))
                            p.grad = (p.grad.detach().float() * inv_grad_scale).to(p.grad.dtype)
                self.param_groups = delegated_groups
                super().step()
            finally:
                self.param_groups = orig_groups
                for p, orig_grad in saved_grads:
                    p.grad = orig_grad
            if not fused_groups:
                return loss

        use_triton_gpu = is_triton_fp16_fused_scale_available()

        param_idx = 0
        for group in fused_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            buf = group["buffer"]
            is_dual = _is_dual_buffer(buf)
            is_t2 = isinstance(buf, str) and buf.strip().lower() == "t2"
            lam = float(group["lam"])
            use_bound = bool(group["bound"])
            bound_ratio = float(group["bound_ratio"])
            bound_floor = float(group["bound_floor"])
            vt = str(group["variance_type"])
            temper = float(group["variance_temper"])
            tau = float(group["tau"])
            cautious = bool(group["cautious"])
            c_ema = float(group["ema_decay"]) if group["cautious_ema_beta"] is None else float(group["cautious_ema_beta"])
            c_min = float(group["cautious_clamp_min"])
            c_wd = bool(group["cautious_weight_decay"])
            cap_r = group["fp16_b_safe_ratio"]
            cap_f = group["fp16_b_safe_floor"]
            use_sr = bool(group["stochastic_rounding"])
            use_rpm = str(group.get("momentum_type", "standard")) == "rpm"
            exec_mode = str(group.get("execution", "auto")).lower()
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
                _validate_supported_dtype(p, "param")
                _validate_supported_dtype(p.grad, "grad")

                st = ensure_param_state(self, p, p, group, True)

                step_num = int(st["step"]) + 1
                st["step"] = step_num
                if is_dual:
                    bc1_nes = 1.0 - (beta1 ** (step_num + 1))
                    bc2 = max(1.0 - (beta2**step_num), 1e-15)
                    if is_t2:
                        c1 = (0.5 * lam) / math.sqrt(bc2)
                        c2 = 0.5 * lam
                    else:
                        c1 = (bc1_nes * tau) / math.sqrt(bc2)
                        c2 = eps * bc1_nes * tau
                    use_rtv = vt == "rtv" and step_num > 1 and temper > 0.0
                    inv_sqrt_bc2_prev = 1.0 / math.sqrt(max(1.0 - (beta2 ** (step_num - 1)), 1e-15)) if use_rtv else 0.0
                else:
                    c1, c2 = 0.0, 0.0
                    use_rtv = False
                    inv_sqrt_bc2_prev = 0.0
                p_seed = (base_seed + cur_idx * 10007) & 0x7FFFFFFF

                master_p = st.get("master_param")
                exp_avg_sq = st.get("exp_avg_sq") if is_dual else None
                triton_eligible = (
                    use_triton_gpu
                    and p.is_cuda
                    and p.is_contiguous()
                    and p.grad.is_contiguous()
                    and st["exp_avg"].is_contiguous()
                    and (exp_avg_sq is None or exp_avg_sq.is_contiguous())
                    and (master_p is None or master_p.is_contiguous())
                )
                if exec_mode == "triton":
                    if not triton_eligible:
                        raise RuntimeError("execution='triton' requested, but Triton fused FP16 kernel is unavailable for this parameter.")
                    can_triton = True
                elif exec_mode == "auto":
                    can_triton = triton_eligible
                else:
                    can_triton = False
                self._last_backend = "triton" if can_triton else "eager"
                step_fn = launch_triton_fp16_fused_scale_step if can_triton else step_eager_fp16_fused_scale
                step_fn(
                    p=p, master_p=master_p, grad=p.grad, exp_avg=st["exp_avg"], exp_avg_sq=exp_avg_sq,
                    scratch=st["scratch"], beta1=beta1, beta2=beta2, c1=c1, c2=c2, lr=lr, weight_decay=wd,
                    eps=eps, inv_grad_scale=inv_grad_scale, bound=use_bound, bound_ratio=bound_ratio,
                    bound_floor=bound_floor, fp16_b_safe_ratio=cap_r, fp16_b_safe_floor=cap_f,
                    use_rtv=use_rtv, variance_temper=temper, inv_sqrt_bc2_prev=inv_sqrt_bc2_prev,
                    use_sr=use_sr, cautious=cautious, cautious_ema_beta=c_ema, cautious_clamp_min=c_min,
                    cautious_wd=c_wd, seed=p_seed, step_num=step_num, buffer=buf, lam=lam, use_rpm=use_rpm,
                )
        return loss
