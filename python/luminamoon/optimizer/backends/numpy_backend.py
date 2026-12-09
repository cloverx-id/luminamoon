from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

from ..config import StepOptions
from ..validation import _decode_state_numpy, _quantize_numpy, _quantize_state_numpy


def _is_fp16_array(arr: Any) -> bool:
    if not hasattr(arr, "dtype"):
        return False
    ds = str(arr.dtype).lower()
    return "float16" in ds or ds in ("f2", "<f2", "=f2")


def _tanh_minimax_numpy(x_in: Any) -> Any:
    # Degree-(13, 6) minimax rational tanh(x) on [-7.9988117, 7.9988117]
    # (adapted from LLVM/MLIR TanhApproximation / Eigen generic_fast_tanh_float; see NOTICE).
    x = np.clip(np.asarray(x_in, dtype=np.float32), np.float32(-7.9988117), np.float32(7.9988117))
    x2 = x * x
    p = np.float32(-2.7607684e-16) * x2 + np.float32(2.000188e-13)
    q = np.float32(1.1982584e-6) * x2 + np.float32(1.1853471e-4)
    p = p * x2 - np.float32(8.604672e-11)
    q = q * x2 + np.float32(2.2684346e-3)
    p = p * x2 + np.float32(5.122297e-8)
    q = q * x2 + np.float32(4.8935246e-3)
    p = p * x2 + np.float32(1.4857224e-5)
    p = p * x2 + np.float32(6.3726193e-4)
    p = p * x2 + np.float32(4.8935246e-3)
    return ((x * p) / q).astype(np.float32, copy=False)


def _radial_scale(r: float, is_triangle: bool) -> float:
    if math.isnan(r):
        return 1.0
    if not math.isfinite(r):
        return 0.0
    if is_triangle:
        if r <= 0.0:
            return 1.0
        if r > 1.0:
            inv_r = 1.0 / r
            inv_r2 = inv_r * inv_r
            return (inv_r + inv_r2) / (1.0 + inv_r + inv_r2)
        return (1.0 + r) / (1.0 + r + r * r)
    if r < 1e-4:
        return 1.0
    x = max(min(r, 7.9988117), -7.9988117)
    x2 = x * x
    p = -2.7607684e-16 * x2 + 2.000188e-13
    q = 1.1982584e-6 * x2 + 1.1853471e-4
    p = p * x2 - 8.604672e-11
    q = q * x2 + 2.2684346e-3
    p = p * x2 + 5.122297e-8
    q = q * x2 + 4.8935246e-3
    p = p * x2 + 1.4857224e-5
    p = p * x2 + 6.3726193e-4
    p = p * x2 + 4.8935246e-3
    return ((x * p) / q) / max(r, 1e-8)


def _rational_bound_numpy(step_val: Any, bound: Any) -> Any:
    b = np.maximum(bound, np.float32(0.0))
    abs_s = np.abs(step_val)
    m = np.minimum(b, abs_s)
    big_m = np.maximum(b, abs_s)
    pos = big_m > np.float32(0.0)
    safe_m = np.where(pos, big_m, np.float32(1.0))
    t = np.where(pos, m / safe_m, np.float32(0.0))
    one_plus_t = np.float32(1.0) + t
    mag = m * (one_plus_t / (one_plus_t + t * t))
    return np.copysign(mag, step_val).astype(np.float32, copy=False)


def _temper_residual_numpy(
    abs_d: Any,
    v_prev: Any,
    m_prev: Any,
    inv_sqrt_bc2_prev: float,
    variance_temper: float,
    eps: float,
) -> Any:
    sigma_prev = np.sqrt(np.maximum(v_prev, np.float32(0.0))) * np.float32(inv_sqrt_bc2_prev)
    scale_ref = np.maximum(sigma_prev, np.abs(m_prev))
    bound = (np.float32(variance_temper) * scale_ref + np.float32(eps)).astype(np.float32, copy=False)
    return _rational_bound_numpy(abs_d, bound)


def _apply_rpm_numpy(m_f32: Any, g_f32: Any, beta1: float, eps: float) -> Any:
    """Pairwise SO(2) Cayley Rotational Pre-Conditioned Momentum (RPM) on adjacent coordinate pairs."""
    flat_m = m_f32.reshape(-1)
    flat_g = g_f32.reshape(-1)
    n_even = flat_m.size & ~1
    if n_even == 0:
        return m_f32
    m0 = flat_m[0:n_even:2]
    m1 = flat_m[1:n_even:2]
    g0 = flat_g[0:n_even:2]
    g1 = flat_g[1:n_even:2]
    # Rescale by pair infinity-norms so large finite m*g never overflows to Inf/Inf = NaN.
    sm = np.maximum(np.abs(m0), np.abs(m1))
    sg = np.maximum(np.abs(g0), np.abs(g1))
    safe_sm = np.where(sm > np.float32(0.0), sm, np.float32(1.0))
    safe_sg = np.where(sg > np.float32(0.0), sg, np.float32(1.0))
    eps_scaled = ((np.float32(eps) / safe_sm) / safe_sg).astype(np.float32, copy=False)
    active = (sm > np.float32(0.0)) & (sg > np.float32(0.0)) & np.isfinite(eps_scaled)
    nm0 = (m0 / safe_sm).astype(np.float32, copy=False)
    nm1 = (m1 / safe_sm).astype(np.float32, copy=False)
    ng0 = (g0 / safe_sg).astype(np.float32, copy=False)
    ng1 = (g1 / safe_sg).astype(np.float32, copy=False)
    c = (nm0 * ng1 - nm1 * ng0).astype(np.float32, copy=False)
    d = (nm0 * ng0 + nm1 * ng1).astype(np.float32, copy=False)
    denom = np.float32(2.0) * np.abs(d) + np.abs(c) + np.where(active, eps_scaled, np.float32(1.0))
    s = np.where(active, (np.float32(1.0 - beta1) * c) / denom, np.float32(0.0)).astype(np.float32)
    s2 = s * s
    inv = np.float32(1.0) / (np.float32(1.0) + s2)
    c_rot = (np.float32(1.0) - s2) * inv
    s_rot = (np.float32(2.0) * s) * inv
    out = flat_m.copy()
    out[0:n_even:2] = (m0 * c_rot - m1 * s_rot).astype(np.float32)
    out[1:n_even:2] = (m0 * s_rot + m1 * c_rot).astype(np.float32)
    return out.reshape(m_f32.shape)


def _apply_numpy_bounds(
    step_val: Any,
    p_init: Any,
    opts: StepOptions,
    bound_scale: float,
    is_fp16: bool,
) -> Any:
    if opts.bound_mode == 1:
        step_val = step_val * bound_scale
    elif opts.bound_mode == 2:
        bf = np.float32(opts.bound_floor)
        if opts.is_triangle:
            b_i = opts.bound_ratio * (np.abs(p_init) + bf)
        else:
            b_i = opts.bound_ratio * np.hypot(p_init, bf)
        if is_fp16:
            b_safe = np.maximum(np.abs(p_init) * 0.01, 1.5e-4)
            b_i = np.minimum(b_i, b_safe)
        if opts.is_triangle:
            step_val = _rational_bound_numpy(step_val, b_i)
        else:
            step_val = b_i * _tanh_minimax_numpy(step_val / np.maximum(b_i, 1e-12))

    if is_fp16 and opts.bound_mode != 2:
        b_safe = np.maximum(np.abs(p_init) * 0.01, 1.5e-4)
        if opts.is_triangle:
            step_val = _rational_bound_numpy(step_val, b_safe)
        else:
            step_val = b_safe * _tanh_minimax_numpy(step_val / b_safe)
    return step_val


def step_numpy_group(
    opt: Any,
    group: Dict[str, Any],
    params: list[Any],
    grads: list[Any],
    exp_avgs: list[Any],
    exp_avg_sqs: list[Any],
    master_params: list[Any],
    scratches: list[Any],
    steps: list[int],
    param_indices: Optional[List[int]] = None,
) -> None:
    if not HAS_NUMPY or np is None:
        raise RuntimeError("NumPy is required for pure-python CPU fallback execution.")

    opts = StepOptions.from_group(group, fallback_seed=getattr(opt, "seed", 1337))

    for i, (p, g, m, sq, mp, sc, step) in enumerate(
        zip(params, grads, exp_avgs, exp_avg_sqs, master_params, scratches, steps)
    ):
        n_elem = int(p.size)
        if n_elem == 0:
            continue

        p_idx = param_indices[i] if param_indices is not None else i
        safe_step = max(int(step), 1)
        seed_m = int((opts.seed + p_idx * 10007) & 0x7FFFFFFF)
        seed_p = int((seed_m + 0x55555555) & 0x7FFFFFFF)
        seed_v = int((seed_m + 0x2A6D365B) & 0x7FFFFFFF)
        weyl_m = int((safe_step * 0x6A09E667) & 0xFFFFFFFF)
        weyl_v = int((safe_step * 0xBB67AE85) & 0xFFFFFFFF)
        weyl_p = int((safe_step * 0x9E3779B9) & 0xFFFFFFFF)

        is_fp16 = _is_fp16_array(p)
        has_master = mp is not None
        p_init = np.array(mp if has_master else p, dtype=np.float32, copy=True)

        g_raw = np.asarray(g, dtype=np.float32)
        valid_g = np.isfinite(g_raw) & (np.abs(g_raw) < 1.0e38)
        g_f32 = np.where(valid_g, np.clip(g_raw, -1.0e18, 1.0e18), 0.0).astype(np.float32, copy=False)
        m_f32 = _decode_state_numpy(m)
        if opts.use_rpm:
            m_f32 = _apply_rpm_numpy(m_f32, g_f32, opts.beta1, opts.eps)

        use_rtv = opts.use_rtv(safe_step)
        inv_sqrt_bc2_prev = opts.inv_sqrt_bc2_prev(safe_step)

        if opts.buffer == 2:
            sq_f32 = _decode_state_numpy(sq)
            m_new = (opts.beta1 * m_f32 + (1.0 - opts.beta1) * g_f32).astype(np.float32)
            clm_m = (opts.beta1 * m_new + (1.0 - opts.beta1) * g_f32).astype(np.float32)
            diff = np.clip(g_f32 - m_new, -1.0e18, 1.0e18)
            abs_d = np.abs(diff).astype(np.float32, copy=False)
            d_mem = (
                _temper_residual_numpy(
                    abs_d, sq_f32, m_f32, inv_sqrt_bc2_prev, opts.variance_temper, opts.eps
                )
                if use_rtv
                else abs_d
            )
            v_new = (opts.beta2 * sq_f32 + (1.0 - opts.beta2) * (d_mem * d_mem)).astype(np.float32)
            c1, c2 = opts.dual_coefficients(safe_step)
            sigma = np.sqrt(np.maximum(v_new, 0.0)) * c1 + c2
            u = _tanh_minimax_numpy(clm_m / np.maximum(sigma, 1e-12))
            _quantize_state_numpy(m, m_new, opts.use_sr, seed_m, step_offset=weyl_m)
            _quantize_state_numpy(sq, v_new, opts.use_sr, seed_v, step_offset=weyl_v)
        elif opts.buffer == "t2":
            sq_f32 = _decode_state_numpy(sq)
            beta1_sq = opts.beta1 * opts.beta1
            one_minus_beta1_sq = 1.0 - beta1_sq
            m_new = (opts.beta1 * m_f32 + (1.0 - opts.beta1) * g_f32).astype(np.float32)
            clm_m = (beta1_sq * m_f32 + one_minus_beta1_sq * g_f32).astype(np.float32)
            diff = np.clip(g_f32 - m_f32, -1.0e18, 1.0e18)
            abs_d = np.abs(diff).astype(np.float32, copy=False)
            d_mem = (
                _temper_residual_numpy(
                    abs_d, sq_f32, m_f32, inv_sqrt_bc2_prev, opts.variance_temper, opts.eps
                )
                if use_rtv
                else abs_d
            )
            v_new = (opts.beta2 * sq_f32 + (1.0 - opts.beta2) * (d_mem * d_mem)).astype(np.float32)
            c_sigma, c_residual = opts.dual_coefficients(safe_step)
            clm_env = (
                beta1_sq * np.abs(m_f32)
                + one_minus_beta1_sq * np.abs(g_f32)
                + c_residual * abs_d
                + c_sigma * np.sqrt(np.maximum(v_new, 0.0))
                + opts.eps
            )
            u = (clm_m / clm_env).astype(np.float32)
            _quantize_state_numpy(m, m_new, opts.use_sr, seed_m, step_offset=weyl_m)
            _quantize_state_numpy(sq, v_new, opts.use_sr, seed_v, step_offset=weyl_v)
        else:
            beta1_sq = opts.beta1 * opts.beta1
            one_minus_beta1_sq = 1.0 - beta1_sq
            m_new = (opts.beta1 * m_f32 + (1.0 - opts.beta1) * g_f32).astype(np.float32)
            clm_m = (beta1_sq * m_f32 + one_minus_beta1_sq * g_f32).astype(np.float32)
            diff = np.clip(g_f32 - m_f32, -1.0e18, 1.0e18)
            clm_env = (
                beta1_sq * np.abs(m_f32)
                + one_minus_beta1_sq * np.abs(g_f32)
                + opts.lam * np.abs(diff)
                + opts.eps
            )
            u = (clm_m / clm_env).astype(np.float32)
            _quantize_state_numpy(m, m_new, opts.use_sr, seed_m, step_offset=weyl_m)

        m_active = (u * g_f32 > 0.0) if opts.cautious else None
        mask_sum = float(np.sum(m_active)) if (opts.cautious and m_active is not None) else 0.0
        u_eff = np.where(m_active, u, np.float32(0.0)) if (opts.cautious and m_active is not None) else u

        use_single_pass = (opts.fused_single_pass and safe_step > 1) or not opts.needs_ema_sync

        if use_single_pass and sc is not None and len(sc) >= 6:
            cautious_scale = float(sc[3]) if opts.cautious else 1.0
            bound_scale = float(sc[4]) if opts.bound_mode == 1 else 1.0
        else:
            if opts.cautious:
                m_bar = max(min(mask_sum / max(float(n_elem), 1.0), 1.0), opts.clamp_min)
                cautious_scale = 1.0 / m_bar
                if sc is not None and len(sc) >= 4:
                    sc[3] = cautious_scale
            else:
                cautious_scale = 1.0

            bound_scale = 1.0
            if opts.bound_mode == 1:
                u_sq_sum = float(np.sum(u_eff * u_eff))
                p_sq_sum = float(np.sum(p_init * p_init))
                norm_delta = math.sqrt(max(u_sq_sum, 0.0)) * cautious_scale
                norm_p = (
                    float(np.linalg.norm(p_init.astype(np.float64)))
                    if math.isinf(p_sq_sum)
                    else math.sqrt(max(p_sq_sum, 0.0))
                )
                radius = opts.bound_ratio * max(norm_p, 1.0)
                bound_scale = _radial_scale((opts.lr * norm_delta) / radius, opts.is_triangle)
                if sc is not None and len(sc) >= 5:
                    sc[4] = bound_scale

        delta_theta = u_eff * cautious_scale if opts.cautious else u
        step_val = _apply_numpy_bounds(
            (opts.lr * delta_theta).astype(np.float32), p_init, opts, bound_scale, is_fp16
        )

        if sc is not None and len(sc) >= 6:
            if use_single_pass:
                if opts.cautious:
                    m_bar = max(min(mask_sum / max(float(n_elem), 1.0), 1.0), opts.clamp_min)
                    sc[3] = opts.ema_decay * cautious_scale + (1.0 - opts.ema_decay) * (1.0 / m_bar)
                if opts.bound_mode == 1:
                    c_eff = float(sc[3]) if opts.cautious else 1.0
                    norm_delta = math.sqrt(max(float(np.sum(u_eff * u_eff)), 0.0)) * c_eff
                    p_sq_post = float(np.sum(p_init * p_init))
                    norm_p = (
                        float(np.linalg.norm(p_init.astype(np.float64)))
                        if math.isinf(p_sq_post)
                        else math.sqrt(max(p_sq_post, 0.0))
                    )
                    radius = opts.bound_ratio * max(norm_p, 1.0)
                    target_b = _radial_scale((opts.lr * norm_delta) / radius, opts.is_triangle)
                    gamma_eff = min(opts.ema_decay, 0.10) if target_b < bound_scale else opts.ema_decay
                    sc[4] = gamma_eff * bound_scale + (1.0 - gamma_eff) * target_b
            sc[:3] = 0.0
            sc[5] = 0.0

        lr_wd = opts.lr * opts.weight_decay
        if lr_wd != 0.0:
            decayed = p_init * np.float32(1.0 - lr_wd)
            if opts.cautious_weight_decay:
                same_sign = (
                    ((step_val >= np.float32(0.0)) & (p_init >= np.float32(0.0)))
                    | ((step_val <= np.float32(0.0)) & (p_init <= np.float32(0.0)))
                )
                p_decayed = np.where(same_sign, decayed, p_init)
            else:
                p_decayed = decayed
        else:
            p_decayed = p_init
        p_updated = (p_decayed - step_val).astype(np.float32)

        if has_master:
            mp[...] = p_updated
            _quantize_numpy(p, p_updated, False, seed_p, step_offset=weyl_p)
        else:
            _quantize_numpy(p, p_updated, opts.use_sr, seed_p, step_offset=weyl_p)
