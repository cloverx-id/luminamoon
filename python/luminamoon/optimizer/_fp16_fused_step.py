"""Fused FP32-register ``grad_scale`` stepping helpers for ``LuminaV``."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import is_dual_buffer, validate_and_normalize_group
from .fp16_scaler import _as_finite_float, _validate_grad_scale
from .state import ensure_param_state
from .validation import HAS_TORCH, _validate_supported_dtype, torch


def validate_fp16_fused_fields(group: Dict[str, Any]) -> None:
    """Validate optional FP16 fused-grad-scale fields on a parameter group."""
    ema_b = group.get("cautious_ema_beta")
    if ema_b is not None:
        ema_val = _as_finite_float(ema_b, "cautious_ema_beta")
        if not (0.0 <= ema_val < 1.0):
            raise ValueError(f"cautious_ema_beta must be in [0, 1), got {ema_val}.")
        group["cautious_ema_beta"] = ema_val
    cap_r = group.get("fp16_b_safe_ratio")
    cap_f = group.get("fp16_b_safe_floor")
    if (cap_r is None) != (cap_f is None):
        raise ValueError("fp16_b_safe_ratio and fp16_b_safe_floor must either both be None or both be positive floats.")
    if cap_r is not None and cap_f is not None:
        r_val = _as_finite_float(cap_r, "fp16_b_safe_ratio")
        f_val = _as_finite_float(cap_f, "fp16_b_safe_floor")
        if r_val <= 0.0 or f_val <= 0.0:
            raise ValueError("fp16_b_safe_ratio and fp16_b_safe_floor must be positive and finite.")
        group["fp16_b_safe_ratio"] = r_val
        group["fp16_b_safe_floor"] = f_val


def uses_fused_fp16_kernel(group: Dict[str, Any]) -> bool:
    """Return True when a parameter group is eligible for the fused FP16 grad-scale kernel."""
    buf = group.get("buffer", 2)
    buf_norm = buf.strip().lower() if isinstance(buf, str) else buf
    return (
        buf_norm in (2, 1, "t1", "t2")
        and group.get("momentum_type", "standard") in ("standard", "rpm")
        and group.get("bound_type", "coordinate") == "coordinate"
        and not bool(group.get("fsdp_sync", False))
    )


def step_luminav_with_grad_scale(
    opt: Any,
    *,
    grad_scale: Any,
    grads: Optional[Any],
    standard_step_fn: Callable[[Optional[Any]], None],
) -> None:
    """Execute a ``LuminaV`` step with fused FP32-register ``grad_scale`` unscaling."""
    if not (HAS_TORCH and torch is not None and getattr(opt, "_is_torch_mode", False)):
        raise RuntimeError("LuminaV.step(grad_scale=...) requires PyTorch Tensor parameters.")

    inv_grad_scale = 1.0 / _validate_grad_scale(grad_scale)

    fused_groups: List[Tuple[int, Dict[str, Any]]] = []
    delegated_groups: List[Dict[str, Any]] = []
    running_offset = 0
    for group in opt.param_groups:
        validate_and_normalize_group(group)
        validate_fp16_fused_fields(group)
        if uses_fused_fp16_kernel(group) and grads is None:
            fused_groups.append((running_offset, group))
        else:
            delegated_groups.append(group)
        running_offset += len(group["params"])

    if delegated_groups:
        # Delegate unsupported modes (such as radial bounds, FSDP2, or explicit grads)
        # to standard LuminaV.step() without mutating caller-owned gradients in place.
        orig_groups = opt.param_groups
        saved_grads: List[Tuple[Any, Any]] = []
        eff_grads = grads
        try:
            if inv_grad_scale != 1.0:
                if grads is None:
                    for group in delegated_groups:
                        for p in group["params"]:
                            if p.grad is None or p.numel() == 0:
                                continue
                            if p.grad.is_sparse:
                                raise RuntimeError("LuminaV does not support sparse gradients.")
                            saved_grads.append((p, p.grad))
                            p.grad = (p.grad.detach().float() * inv_grad_scale).to(p.grad.dtype)
                elif isinstance(grads, (list, tuple)):
                    eff_grads = [
                        None if g is None else (g.detach().float() * inv_grad_scale).to(g.dtype)
                        for g in grads
                    ]
                elif isinstance(grads, dict):
                    eff_grads = {
                        k: (None if g is None else (g.detach().float() * inv_grad_scale).to(g.dtype))
                        for k, g in grads.items()
                    }
            opt.param_groups = delegated_groups
            standard_step_fn(eff_grads)
        finally:
            opt.param_groups = orig_groups
            for p, orig_grad in saved_grads:
                p.grad = orig_grad
        if not fused_groups:
            return

    from ._fp16_fused_kernels import (
        is_triton_fp16_fused_scale_available,
        launch_triton_fp16_fused_scale_step,
        step_eager_fp16_fused_scale,
    )

    use_triton_gpu = is_triton_fp16_fused_scale_available()

    for group_offset, group in fused_groups:
        lr = float(group["lr"])
        beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        buf = group["buffer"]
        is_dual = is_dual_buffer(buf)
        is_t2 = isinstance(buf, str) and buf.strip().lower() == "t2"
        lam = float(group["lam"])
        use_bound = bool(group["bound"])
        bound_ratio = float(group["bound_ratio"])
        bound_floor = float(group["bound_floor"])
        vt = str(group["variance_type"])
        temper = float(group["variance_temper"])
        tau = float(group["tau"])
        cautious = bool(group["cautious"])
        c_ema_raw = group.get("cautious_ema_beta")
        c_ema = float(group["ema_decay"]) if c_ema_raw is None else float(c_ema_raw)
        c_min = float(group["cautious_clamp_min"])
        c_wd = bool(group["cautious_weight_decay"])
        cap_r = group.get("fp16_b_safe_ratio")
        cap_f = group.get("fp16_b_safe_floor")
        use_sr = bool(group["stochastic_rounding"])
        use_rpm = str(group.get("momentum_type", "standard")) == "rpm"
        exec_mode = str(group.get("execution", "auto")).lower()
        base_seed = int(group["seed"])

        for local_idx, p in enumerate(group["params"]):
            cur_idx = group_offset + local_idx
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError("LuminaV does not support sparse gradients.")
            if p.numel() == 0:
                continue
            _validate_supported_dtype(p, "param")
            _validate_supported_dtype(p.grad, "grad")

            st = ensure_param_state(opt, p, p, group, True)

            step_num = int(st["step"]) + 1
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
                    raise RuntimeError(
                        "execution='triton' requested, but Triton fused FP16 kernel is unavailable for this parameter."
                    )
                can_triton = True
            elif exec_mode == "auto":
                can_triton = triton_eligible
            else:
                can_triton = False
            opt._last_backend = "triton" if can_triton else "eager"
            step_fn = launch_triton_fp16_fused_scale_step if can_triton else step_eager_fp16_fused_scale
            step_fn(
                p=p,
                master_p=master_p,
                grad=p.grad,
                exp_avg=st["exp_avg"],
                exp_avg_sq=exp_avg_sq,
                scratch=st["scratch"],
                beta1=beta1,
                beta2=beta2,
                c1=c1,
                c2=c2,
                lr=lr,
                weight_decay=wd,
                eps=eps,
                inv_grad_scale=inv_grad_scale,
                bound=use_bound,
                bound_ratio=bound_ratio,
                bound_floor=bound_floor,
                fp16_b_safe_ratio=cap_r,
                fp16_b_safe_floor=cap_f,
                use_rtv=use_rtv,
                variance_temper=temper,
                inv_sqrt_bc2_prev=inv_sqrt_bc2_prev,
                use_sr=use_sr,
                cautious=cautious,
                cautious_ema_beta=c_ema,
                cautious_clamp_min=c_min,
                cautious_wd=c_wd,
                seed=p_seed,
                step_num=step_num,
                buffer=buf,
                lam=lam,
                use_rpm=use_rpm,
            )
            st["step"] = step_num
