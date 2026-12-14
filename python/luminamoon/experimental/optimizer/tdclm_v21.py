"""Experimental v2.1.0 optimizer candidates (`LuminaVExperimentalV21`).

Tests three v2.1 research candidates on top of production Weyl stochastic rounding
(``torch_ops._sr_quantize``) and rational step bounding (``torch_ops._rational_bound_torch``)
without modifying stable production ``LuminaV`` APIs:

1. ``cautious: bool | Literal["off", "full", "momentum"] = False`` (discrete-time adaptation
   of continuous-time Liang et al., ICLR 2026 Eq. 5 alongside v2.0 full masking and off default).
2. ``beta2_state`` decoupled momentum horizon for 1-buffer ``TD-CLM`` (0 extra bytes;
   uses the production ``beta1^2`` lookahead, triangle-inequality upper-bound denominator, and rational
   coordinate bound so ``cautious=False, beta2_state=None, eco_feedback=False`` matches
   production ``LuminaV(buffer="t1")`` as a direct baseline).
3. ``eco_feedback`` bounded zero-memory weight quantization error-feedback adaptation
   (inspired by ECO, ``arXiv:2601.22101``) and configurable pure-FP16 safety bound calibration
   (``fp16_b_safe_ratio``, ``fp16_b_safe_floor``).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, Literal, Optional, Tuple, Union

import torch
from torch.optim import Optimizer

from luminamoon.optimizer.torch_ops import _rational_bound_torch

from .._warnings import warn_experimental
from ._t2_l1_step import _derive_param_weyl_sr, _store_updated_param

CautiousOption = Union[bool, Literal["off", "full", "momentum"]]
V21BufferMode = Literal["1", "t2"]


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool ({value!r}).")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def _normalize_cautious(value: Any) -> Literal["off", "full", "momentum"]:
    if isinstance(value, bool):
        return "full" if value else "off"
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("off", "full", "momentum"):
            return low  # type: ignore[return-value]
    raise ValueError(f"cautious must be bool or one of 'off', 'full', 'momentum', got {value!r}.")


def _validate_group_options(group: Dict[str, Any]) -> None:
    lr = _as_finite_float(group["lr"], "lr")
    if lr < 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")
    betas = group["betas"]
    if len(betas) != 2:
        raise ValueError(f"Invalid betas: {betas}")
    b1 = _as_finite_float(betas[0], "betas[0]")
    b2 = _as_finite_float(betas[1], "betas[1]")
    if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
        raise ValueError(f"Invalid betas: {betas}")
    eps = _as_finite_float(group["eps"], "eps")
    if eps <= 0.0:
        raise ValueError(f"Invalid eps: {eps}")
    wd = _as_finite_float(group["weight_decay"], "weight_decay")
    if wd < 0.0:
        raise ValueError(f"Invalid weight_decay: {wd}")
    lam = _as_finite_float(group["lam"], "lam")
    if lam < 0.0:
        raise ValueError(f"Invalid lam: {lam}")
    buf = str(group["buffer"])
    if buf not in ("1", "t2"):
        raise ValueError(f"buffer must be '1' or 't2', got {buf!r}.")
    _normalize_cautious(group["cautious"])
    c_min = _as_finite_float(group["cautious_clamp_min"], "cautious_clamp_min")
    if not (0.0 < c_min <= 1.0):
        raise ValueError(f"cautious_clamp_min must be in (0, 1], got {c_min}.")
    b2_state = group.get("beta2_state")
    if b2_state is not None:
        if buf != "1":
            raise ValueError("beta2_state is only supported when buffer='1'.")
        b2s = _as_finite_float(b2_state, "beta2_state")
        if not (0.0 <= b2s < 1.0):
            raise ValueError(f"beta2_state must be in [0, 1) or None, got {b2_state}.")
    eco_alpha = _as_finite_float(group["eco_alpha"], "eco_alpha")
    if eco_alpha < 0.0:
        raise ValueError(f"eco_alpha must be non-negative and finite, got {eco_alpha}.")
    bound_ratio = _as_finite_float(group["bound_ratio"], "bound_ratio")
    bound_floor = _as_finite_float(group["bound_floor"], "bound_floor")
    if bound_ratio < 0.0 or bound_floor <= 0.0:
        raise ValueError("bound_ratio must be >= 0 (finite) and bound_floor must be > 0 (finite).")
    fp16_ratio = _as_finite_float(group["fp16_b_safe_ratio"], "fp16_b_safe_ratio")
    fp16_floor = _as_finite_float(group["fp16_b_safe_floor"], "fp16_b_safe_floor")
    if fp16_ratio <= 0.0 or fp16_floor <= 0.0:
        raise ValueError("fp16_b_safe_ratio and fp16_b_safe_floor must be positive and finite.")


class LuminaVExperimentalV21(Optimizer):
    """Experimental optimizer testing v2.1.0 candidates (momentum-only cautious, decoupled beta2, ECO feedback).

    Note: ``buffer="1"`` aligns with production ``LuminaV(buffer="t1")`` (``beta1^2`` lookahead,
    triangle-inequality upper-bound denominator, and rational step bound) for direct ablations, whereas
    ``buffer="t2"`` uses a zero-sqrt L1-belief prototype distinct from production
    ``LuminaV(buffer="t2")`` (L2-sqrt variance).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 8e-2,
        *,
        lam: float = 0.3,
        buffer: V21BufferMode = "1",
        cautious: CautiousOption = False,
        cautious_clamp_min: float = 0.5,
        cautious_weight_decay: bool = False,
        beta2_state: Optional[float] = None,
        eco_feedback: bool = False,
        eco_alpha: float = 0.25,
        bound: bool = True,
        bound_ratio: float = 0.05,
        bound_floor: float = 1e-2,
        fp16_b_safe_ratio: float = 0.01,
        fp16_b_safe_floor: float = 1.5e-4,
        stochastic_rounding: bool = True,
        warn: bool = True,
    ) -> None:
        warn_experimental("luminamoon.experimental.optimizer.LuminaVExperimentalV21", warn=warn, stacklevel=3)
        defaults = dict(
            lr=_as_finite_float(lr, "lr"),
            betas=(_as_finite_float(betas[0], "betas[0]"), _as_finite_float(betas[1], "betas[1]")),
            eps=_as_finite_float(eps, "eps"),
            weight_decay=_as_finite_float(weight_decay, "weight_decay"),
            lam=_as_finite_float(lam, "lam"),
            buffer=str(buffer),
            cautious=cautious,
            cautious_clamp_min=_as_finite_float(cautious_clamp_min, "cautious_clamp_min"),
            cautious_weight_decay=bool(cautious_weight_decay),
            beta2_state=None if beta2_state is None else _as_finite_float(beta2_state, "beta2_state"),
            eco_feedback=bool(eco_feedback),
            eco_alpha=_as_finite_float(eco_alpha, "eco_alpha"),
            bound=bool(bound),
            bound_ratio=_as_finite_float(bound_ratio, "bound_ratio"),
            bound_floor=_as_finite_float(bound_floor, "bound_floor"),
            fp16_b_safe_ratio=_as_finite_float(fp16_b_safe_ratio, "fp16_b_safe_ratio"),
            fp16_b_safe_floor=_as_finite_float(fp16_b_safe_floor, "fp16_b_safe_floor"),
            stochastic_rounding=bool(stochastic_rounding),
        )
        _validate_group_options(defaults)
        super().__init__(params, defaults)

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        merged = {**self.defaults, **param_group}
        _validate_group_options(merged)
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        raw_states = state_dict.get("state", {})
        saved_fp32: Dict[Any, Dict[str, torch.Tensor]] = {}
        for k_id, st_dict in raw_states.items():
            if not isinstance(st_dict, dict):
                continue
            kept = {
                sk: sv.detach().clone()
                for sk, sv in st_dict.items()
                if sk in ("m", "s") and isinstance(sv, torch.Tensor)
            }
            if kept:
                saved_fp32[k_id] = kept

        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for k, v in self.defaults.items():
                group.setdefault(k, v)
            _validate_group_options(group)
        param_ids = [p_id for grp in state_dict.get("param_groups", []) for p_id in grp.get("params", [])]
        params_flat = [p for grp in self.param_groups for p in grp.get("params", [])]
        for p_id, p in zip(param_ids, params_flat):
            st = self.state.get(p)
            if not isinstance(st, dict):
                continue
            raw_for_p = saved_fp32.get(p_id)
            if raw_for_p:
                for sk, sv in raw_for_p.items():
                    st[sk] = sv.to(device=p.device, dtype=torch.float32, copy=True)
            else:
                for sk in ("m", "s"):
                    buf = st.get(sk)
                    if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                        st[sk] = buf.to(device=p.device, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for g_idx, group in enumerate(self.param_groups):
            _validate_group_options(group)
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            lam = float(group["lam"])
            buf_mode = str(group["buffer"])
            cautious_mode = _normalize_cautious(group["cautious"])
            c_min = float(group["cautious_clamp_min"])
            use_cwd = bool(group["cautious_weight_decay"])
            b2_state = group["beta2_state"]
            use_eco = bool(group["eco_feedback"])
            eco_alpha = float(group["eco_alpha"])
            use_bound = bool(group["bound"])
            bound_ratio = float(group["bound_ratio"])
            bound_floor = float(group["bound_floor"])
            fp16_ratio = float(group["fp16_b_safe_ratio"])
            fp16_floor = float(group["fp16_b_safe_floor"])
            use_sr = bool(group["stochastic_rounding"])

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("LuminaVExperimentalV21 does not support sparse gradients.")
                if p.numel() == 0:
                    continue

                g_raw = p.grad.detach().to(torch.float32)
                g_valid = torch.isfinite(g_raw) & (g_raw.abs() < 1e38)
                g = torch.where(g_valid, g_raw.clamp(-1e18, 1e18), torch.zeros_like(g_raw))
                w = p.detach().to(torch.float32)
                st = self.state[p]
                step_num = int(st.get("step", 0)) + 1
                st["step"] = step_num

                m_prev = st["m"] if (step_num > 1 and "m" in st) else torch.zeros_like(g)
                s_prev = st["s"] if (buf_mode == "t2" and step_num > 1 and "s" in st) else (torch.zeros_like(g) if buf_mode == "t2" else None)

                # Discrete-time adaptation of continuous-time Liang et al., ICLR 2026 Eq. 5:
                # mask only momentum via sign comparison (avoiding FP32 product underflow)
                # and leave (1 - beta1) * g unmasked.
                if cautious_mode == "momentum" and step_num > 1:
                    m_aligned = ((m_prev > 0.0) & (g > 0.0)) | ((m_prev < 0.0) & (g < 0.0))
                    m_mask = m_aligned.to(torch.float32)
                    phi_m = m_mask.mean().clamp(min=c_min)
                    m_dir_prev = m_prev * (m_mask / phi_m)
                else:
                    m_dir_prev = m_prev

                if buf_mode == "1":
                    # Production TD-CLM lookahead (beta1^2) + triangle-inequality upper-bound denominator with
                    # optional decoupled state beta2_state (0 extra bytes).
                    beta1_sq = beta1 * beta1
                    one_m_b1_sq = 1.0 - beta1_sq
                    m_eff = beta1_sq * m_dir_prev + one_m_b1_sq * g
                    defect = (g - m_prev).clamp(-1e18, 1e18).abs()
                    denom = beta1_sq * m_dir_prev.abs() + one_m_b1_sq * g.abs() + lam * defect + eps
                    u = m_eff / denom
                    b_state = beta1 if b2_state is None else float(b2_state)
                    m_new = b_state * m_prev + (1.0 - b_state) * g
                    s_scale = denom
                    eco_state_weight = 1.0 - b_state
                else:
                    assert s_prev is not None
                    m_eff = beta1 * m_dir_prev + (1.0 - beta1) * g
                    m_new = beta1 * m_prev + (1.0 - beta1) * g
                    defect = (g - m_prev).abs() if step_num > 1 else (g - m_new).abs()
                    s_new = beta2 * s_prev + (1.0 - beta2) * defect
                    bc1 = max(1.0 - (beta1 ** step_num), 1e-15)
                    bc2 = max(1.0 - (beta2 ** step_num), 1e-15)
                    s_hat = s_new / bc2
                    raw_u = (m_eff / bc1) / (s_hat + eps)
                    u = torch.where(torch.isinf(raw_u), raw_u.sign(), raw_u / (1.0 + raw_u.abs()))
                    st["s"] = s_new
                    s_scale = s_hat
                    eco_state_weight = 1.0 - beta1

                if cautious_mode == "full":
                    u_aligned = ((u > 0.0) & (g > 0.0)) | ((u < 0.0) & (g < 0.0))
                    u_mask = u_aligned.to(torch.float32)
                    phi_u = u_mask.mean().clamp(min=c_min)
                    u = u * (u_mask / phi_u)

                step_val = lr * u
                is_fp16 = p.dtype == torch.float16
                if use_bound and bound_ratio > 0.0:
                    b_i = bound_ratio * (w.abs() + bound_floor)
                    if is_fp16:
                        b_safe = torch.clamp_min(w.abs() * fp16_ratio, fp16_floor)
                        b_i = torch.minimum(b_i, b_safe)
                    step_val = _rational_bound_torch(step_val, b_i)
                elif is_fp16:
                    b_safe = torch.clamp_min(w.abs() * fp16_ratio, fp16_floor)
                    step_val = _rational_bound_torch(step_val, b_safe)

                if wd != 0.0:
                    if use_cwd:
                        same_sign = (((step_val >= 0.0) & (w >= 0.0)) | ((step_val <= 0.0) & (w <= 0.0))).to(torch.float32)
                        w = w - lr * wd * w * same_sign
                    else:
                        w = w - lr * wd * w

                w_next = w - step_val
                seed_p, weyl_p = _derive_param_weyl_sr(g_idx, p_idx, step_num)
                _store_updated_param(p, w_next, use_sr=use_sr, seed=seed_p, step_offset=weyl_p)

                # Bounded zero-memory weight error-feedback adaptation (inspired by ECO, arXiv:2601.22101).
                # Uses s_scale.clamp(min=eps) so small/zero gradients do not trigger spurious updates.
                if use_eco and p.dtype in (torch.bfloat16, torch.float16) and lr > 0.0:
                    quant_err = p.detach().to(torch.float32) - w_next
                    scale_ref = s_scale.clamp(min=eps, max=10.0)
                    fb = (quant_err / max(lr, 1e-4)).clamp(-1.0, 1.0) * scale_ref
                    m_new = m_new + eco_alpha * eco_state_weight * fb

                st["m"] = m_new

        return loss


__all__ = ["CautiousOption", "LuminaVExperimentalV21", "V21BufferMode"]
