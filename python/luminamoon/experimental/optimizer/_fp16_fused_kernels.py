"""Triton CUDA and PyTorch eager kernels for ``LuminaVFP16FusedExperimental``.

Applies ``inv_grad_scale`` in FP32 registers before updating moments (keeping ``m`` and ``v``
in unscaled units across dynamic scale changes without writing back to FP16 grads),
preserves Bitwise-BF16 state promotion for ``float16`` parameters, and supports all four
LuminaV buffer modes (``2``, ``1``, ``"t1"``, ``"t2"``) with unified coordinate bounds and an
opt-in FP16 safety cap.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor

from luminamoon.optimizer.backends.triton.common import (
    HAS_TRITON,
    _derive_seeds_and_weyl_dual,
    _derive_seeds_and_weyl_single,
    _load_state_buffer,
    _lumina_post_step_ema_kernel,
    _store_param,
    _store_state_buffer,
    _triton_apply_rpm,
    _triton_apply_wd,
    _triton_rational_bound,
    _triton_tanh_fast,
    _triton_temper_residual,
    tl,
    triton,
)
from luminamoon.optimizer.constants import EAGER_ELEM_CHUNK_SIZE
from luminamoon.optimizer.torch_ops import (
    _apply_master_update,
    _apply_rpm_torch,
    _decode_state_f32,
    _encode_state_from_f32,
    _rational_bound_torch,
    _sr_apply_step_val,
    _tanh_minimax_torch,
    _temper_residual_torch,
)

# Buffer mode codes for Triton constexpr dispatch:
# 0 = buffer=2 (Dual-Buffer CLM), 1 = buffer=1 (TD-CLM), 2 = buffer="t1", 3 = buffer="t2".
_BUF_MODE_MAP = {2: 0, 1: 1, "t1": 2, "t2": 3}


def _buffer_mode_code(buffer: Any) -> int:
    key = buffer.strip().lower() if isinstance(buffer, str) else buffer
    if key not in _BUF_MODE_MAP:
        raise ValueError(f"Unsupported buffer mode for fused FP16 kernel: {buffer!r}.")
    return _BUF_MODE_MAP[key]


if HAS_TRITON:

    @triton.jit(do_not_specialize=["seed", "step_i32", "shard_offset"])
    def _lumina_fp16_fused_scale_kernel(
        p_ptr, master_p_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, scratch_ptr,
        n_elements, beta1, beta2, c1, c2, lam, lr, weight_decay, eps, inv_grad_scale,
        bound_ratio, bound_floor, fp16_b_safe_ratio, fp16_b_safe_floor,
        variance_temper, inv_sqrt_bc2_prev, seed, step_i32, shard_offset,
        buf_mode: tl.constexpr, dtype_mode: tl.constexpr, state_dtype_mode: tl.constexpr,
        use_sr: tl.constexpr, cautious: tl.constexpr, has_master: tl.constexpr,
        use_rtv: tl.constexpr, use_rpm: tl.constexpr, use_bound: tl.constexpr, has_fp16_cap: tl.constexpr,
        cautious_wd: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        prng_offsets = (offsets + shard_offset).to(tl.int32)
        mask = offsets < n_elements

        is_dual: tl.constexpr = (buf_mode == 0) or (buf_mode == 3)
        is_triangle: tl.constexpr = (buf_mode == 2) or (buf_mode == 3)

        if is_dual:
            seed_m, seed_p, seed_v, weyl_m, weyl_v, weyl_p = _derive_seeds_and_weyl_dual(seed, step_i32)
        else:
            seed_m, seed_p, weyl_m, weyl_p = _derive_seeds_and_weyl_single(seed, step_i32)
            seed_v = seed_m
            weyl_v = weyl_m

        mask_sum_ptr = scratch_ptr + 0
        cautious_scale = tl.load(scratch_ptr + 3) if cautious else 1.0

        p_init = (
            tl.load(master_p_ptr + offsets, mask=mask, other=0.0)
            if has_master
            else tl.load(p_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        )

        # Unscale gradient in FP32 registers to avoid FP16 underflow from in-place unscaling on p.grad.
        g_unscaled = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * inv_grad_scale
        is_finite_g = (g_unscaled == g_unscaled) & (g_unscaled < 1e38) & (g_unscaled > -1e38)
        g = tl.where(is_finite_g, tl.maximum(tl.minimum(g_unscaled, 1e18), -1e18), 0.0)

        m = _load_state_buffer(exp_avg_ptr, offsets, mask, state_dtype_mode)
        if use_rpm:
            m = _triton_apply_rpm(m, g, beta1, eps, BLOCK_SIZE)
        m_new = beta1 * m + (1.0 - beta1) * g

        if buf_mode == 0:
            v = _load_state_buffer(exp_avg_sq_ptr, offsets, mask, state_dtype_mode)
            clm_m = beta1 * m_new + (1.0 - beta1) * g
            diff = tl.maximum(tl.minimum(g - m_new, 1e18), -1e18)
            abs_d = tl.abs(diff)
            d_mem = _triton_temper_residual(abs_d, v, m, inv_sqrt_bc2_prev, variance_temper, eps) if use_rtv else abs_d
            v_new = beta2 * v + (1.0 - beta2) * (d_mem * d_mem)
            sigma = tl.sqrt(tl.maximum(v_new, 0.0)) * c1 + c2
            u = _triton_tanh_fast(clm_m / tl.maximum(sigma, 1e-12))
            _store_state_buffer(exp_avg_sq_ptr, offsets, prng_offsets, v_new, mask, seed_v, weyl_v, state_dtype_mode, use_sr)
        elif buf_mode == 3:
            v = _load_state_buffer(exp_avg_sq_ptr, offsets, mask, state_dtype_mode)
            diff = tl.maximum(tl.minimum(g - m, 1e18), -1e18)
            abs_d = tl.abs(diff)
            d_mem = _triton_temper_residual(abs_d, v, m, inv_sqrt_bc2_prev, variance_temper, eps) if use_rtv else abs_d
            v_new = beta2 * v + (1.0 - beta2) * (d_mem * d_mem)
            beta1_sq = beta1 * beta1
            one_minus_beta1_sq = 1.0 - beta1_sq
            num = beta1_sq * m + one_minus_beta1_sq * g
            sigma_t = tl.sqrt(tl.maximum(v_new, 0.0)) * c1
            den = beta1_sq * tl.abs(m) + one_minus_beta1_sq * tl.abs(g) + c2 * abs_d + sigma_t + eps
            u = num / den
            _store_state_buffer(exp_avg_sq_ptr, offsets, prng_offsets, v_new, mask, seed_v, weyl_v, state_dtype_mode, use_sr)
        else:
            beta1_sq = beta1 * beta1
            one_minus_beta1_sq = 1.0 - beta1_sq
            clm_m = beta1_sq * m + one_minus_beta1_sq * g
            diff = tl.maximum(tl.minimum(g - m, 1e18), -1e18)
            clm_env = beta1_sq * tl.abs(m) + one_minus_beta1_sq * tl.abs(g) + lam * tl.abs(diff) + eps
            u = clm_m / clm_env

        m_mask = tl.where((u * g) > 0.0, 1.0, 0.0)
        _store_state_buffer(exp_avg_ptr, offsets, prng_offsets, m_new, mask, seed_m, weyl_m, state_dtype_mode, use_sr)

        step_val = lr * ((u * m_mask) * cautious_scale if cautious else u)
        if use_bound:
            abs_p = tl.abs(p_init)
            if is_triangle:
                b_i = bound_ratio * (abs_p + bound_floor)
            else:
                hi = tl.maximum(abs_p, bound_floor)
                lo = tl.minimum(abs_p, bound_floor)
                ratio = tl.where(hi > 0.0, lo / tl.where(hi > 0.0, hi, 1.0), 0.0)
                b_i = bound_ratio * (hi * tl.sqrt(1.0 + ratio * ratio))
            if has_fp16_cap:
                b_i = tl.minimum(b_i, tl.maximum(abs_p * fp16_b_safe_ratio, fp16_b_safe_floor))
            if is_triangle:
                step_val = _triton_rational_bound(step_val, b_i)
            else:
                step_val = b_i * _triton_tanh_fast(step_val / tl.maximum(b_i, 1e-12))
        elif has_fp16_cap:
            b_safe = tl.maximum(tl.abs(p_init) * fp16_b_safe_ratio, fp16_b_safe_floor)
            if is_triangle:
                step_val = _triton_rational_bound(step_val, b_safe)
            else:
                step_val = b_safe * _triton_tanh_fast(step_val / tl.maximum(b_safe, 1e-12))

        p_updated = _triton_apply_wd(p_init, step_val, lr, weight_decay, cautious_wd) - step_val
        if has_master:
            tl.store(master_p_ptr + offsets, p_updated, mask=mask)
            _store_param(p_ptr, offsets, prng_offsets, p_updated, mask, seed_p, weyl_p, dtype_mode, False)
        else:
            _store_param(p_ptr, offsets, prng_offsets, p_updated, mask, seed_p, weyl_p, dtype_mode, use_sr)

        if cautious:
            tl.atomic_add(mask_sum_ptr, tl.sum(tl.where(mask, m_mask, 0.0), axis=0))

else:
    _lumina_fp16_fused_scale_kernel: Any = None


def is_triton_fp16_fused_scale_available() -> bool:
    return bool(HAS_TRITON and _lumina_fp16_fused_scale_kernel is not None and torch.cuda.is_available())


def _dtype_mode_code(dt: torch.dtype) -> int:
    if dt == torch.bfloat16:
        return 1
    if dt == torch.float16:
        return 2
    return 0


def launch_triton_fp16_fused_scale_step(
    *,
    p: Tensor, master_p: Optional[Tensor], grad: Tensor, exp_avg: Tensor, exp_avg_sq: Optional[Tensor], scratch: Tensor,
    beta1: float, beta2: float, c1: float, c2: float, lr: float, weight_decay: float, eps: float,
    inv_grad_scale: float, bound: bool, bound_ratio: float, bound_floor: float,
    fp16_b_safe_ratio: Optional[float], fp16_b_safe_floor: Optional[float],
    use_rtv: bool, variance_temper: float, inv_sqrt_bc2_prev: float, use_sr: bool,
    cautious: bool, cautious_ema_beta: float, cautious_clamp_min: float, cautious_wd: bool,
    seed: int, step_num: int, shard_offset: int = 0, buffer: Any = 2, lam: float = 0.30, use_rpm: bool = False,
) -> None:
    if not HAS_TRITON or _lumina_fp16_fused_scale_kernel is None:
        raise RuntimeError("Triton CUDA backend is unavailable for launch_triton_fp16_fused_scale_step.")
    n_elements = p.numel()
    if n_elements == 0:
        return

    buf_mode = _buffer_mode_code(buffer)
    is_triangle = buf_mode in (2, 3)
    dtype_mode = _dtype_mode_code(p.dtype)
    state_dtype_mode = _dtype_mode_code(exp_avg.dtype)
    has_master = master_p is not None
    use_bound = bool(bound and bound_ratio > 0.0)
    has_fp16_cap = bool(dtype_mode == 2 and fp16_b_safe_ratio is not None and fp16_b_safe_floor is not None)
    cap_ratio = float(fp16_b_safe_ratio) if has_fp16_cap and fp16_b_safe_ratio is not None else 0.0
    cap_floor = float(fp16_b_safe_floor) if has_fp16_cap and fp16_b_safe_floor is not None else 1.0
    v_ptr = exp_avg_sq if exp_avg_sq is not None else exp_avg

    block_size = 1024
    _lumina_fp16_fused_scale_kernel[(triton.cdiv(n_elements, block_size),)](
        p, master_p if has_master else p, grad, exp_avg, v_ptr, scratch,
        n_elements, beta1, beta2, c1, c2, lam, lr, weight_decay, eps, inv_grad_scale,
        bound_ratio, bound_floor, cap_ratio, cap_floor, variance_temper, inv_sqrt_bc2_prev,
        seed, step_num, shard_offset,
        buf_mode=buf_mode, dtype_mode=dtype_mode, state_dtype_mode=state_dtype_mode, use_sr=use_sr,
        cautious=cautious, has_master=has_master, use_rtv=use_rtv, use_rpm=use_rpm,
        use_bound=use_bound, has_fp16_cap=has_fp16_cap, cautious_wd=cautious_wd,
        BLOCK_SIZE=block_size,
    )
    if cautious:
        _lumina_post_step_ema_kernel[(1,)](
            scratch, float(n_elements), lr, cautious_clamp_min, cautious_ema_beta,
            bound_mode=0, bound_ratio=bound_ratio, cautious=True, is_triangle=is_triangle,
        )


def step_eager_fp16_fused_scale(
    *,
    p: Tensor, master_p: Optional[Tensor], grad: Tensor, exp_avg: Tensor, exp_avg_sq: Optional[Tensor], scratch: Tensor,
    beta1: float, beta2: float, c1: float, c2: float, lr: float, weight_decay: float, eps: float,
    inv_grad_scale: float, bound: bool, bound_ratio: float, bound_floor: float,
    fp16_b_safe_ratio: Optional[float], fp16_b_safe_floor: Optional[float],
    use_rtv: bool, variance_temper: float, inv_sqrt_bc2_prev: float, use_sr: bool,
    cautious: bool, cautious_ema_beta: float, cautious_clamp_min: float, cautious_wd: bool,
    seed: int, step_num: int, chunk_size: int = EAGER_ELEM_CHUNK_SIZE, buffer: Any = 2, lam: float = 0.30, use_rpm: bool = False,
) -> None:
    buf_mode = _buffer_mode_code(buffer)
    is_dual = buf_mode in (0, 3)
    is_triangle = buf_mode in (2, 3)
    n_elem = p.numel()
    if n_elem == 0:
        return
    has_master = master_p is not None
    p_work = p if p.is_contiguous() else p.contiguous()
    g_work = grad if grad.is_contiguous() else grad.contiguous()
    m_work = exp_avg if exp_avg.is_contiguous() else exp_avg.contiguous()
    v_work = (exp_avg_sq if exp_avg_sq.is_contiguous() else exp_avg_sq.contiguous()) if (is_dual and exp_avg_sq is not None) else None
    ref_work = (master_p if master_p.is_contiguous() else master_p.contiguous()) if master_p is not None else p_work

    flat_p, flat_g = p_work.view(-1), g_work.view(-1)
    flat_m, flat_ref = m_work.view(-1), ref_work.view(-1)
    flat_v = v_work.view(-1) if v_work is not None else None

    seed_m = seed & 0x7FFFFFFF
    seed_p = (seed_m + 0x55555555) & 0x7FFFFFFF
    seed_v = (seed_m + 0x2A6D365B) & 0x7FFFFFFF
    weyl_m = (step_num * 0x6A09E667) & 0xFFFFFFFF
    weyl_v = (step_num * 0xBB67AE85) & 0xFFFFFFFF
    weyl_p = (step_num * 0x9E3779B9) & 0xFFFFFFFF

    cautious_scale = float(scratch[3].item()) if cautious else 1.0
    use_bound = bool(bound and bound_ratio > 0.0)
    has_fp16_cap = bool(p.dtype == torch.float16 and fp16_b_safe_ratio is not None and fp16_b_safe_floor is not None)
    mask_sum_acc = 0.0

    step_chunk = max(2, chunk_size & ~1) if use_rpm else max(1, chunk_size)
    for offset in range(0, n_elem, step_chunk):
        end = min(offset + step_chunk, n_elem)
        p_c, g_c = flat_p[offset:end], flat_g[offset:end]
        m_c, ref_c = flat_m[offset:end], flat_ref[offset:end]

        g_unscaled = g_c.float() * inv_grad_scale
        valid_g = torch.isfinite(g_unscaled) & (torch.abs(g_unscaled) < 1.0e38)
        g_clean = torch.where(valid_g, g_unscaled.clamp(-1e18, 1e18), torch.zeros_like(g_unscaled))

        m_f32 = _decode_state_f32(m_c)
        if use_rpm:
            m_f32 = _apply_rpm_torch(m_f32, g_clean, beta1, eps)
        m_new = m_f32.mul(beta1).add(g_clean, alpha=1.0 - beta1)

        if buf_mode == 0:
            assert flat_v is not None
            v_c = flat_v[offset:end]
            v_f32 = _decode_state_f32(v_c)
            clm_m = m_new.mul(beta1).add(g_clean, alpha=1.0 - beta1)
            diff = (g_clean - m_new).clamp(-1e18, 1e18)
            abs_d = torch.abs(diff)
            d_mem = (
                _temper_residual_torch(abs_d, v_f32, m_f32, inv_sqrt_bc2_prev, variance_temper, eps)
                if use_rtv
                else abs_d
            )
            v_new = v_f32.mul(beta2).addcmul(d_mem, d_mem, value=1.0 - beta2)
            sigma = torch.sqrt(torch.clamp_min(v_new, 0.0)).mul(c1).add(c2)
            u = _tanh_minimax_torch(clm_m / torch.clamp_min(sigma, 1e-12))
            _encode_state_from_f32(v_c, v_new, use_sr=use_sr, seed=seed_v, offset_base=offset, step_offset=weyl_v)
        elif buf_mode == 3:
            assert flat_v is not None
            v_c = flat_v[offset:end]
            v_f32 = _decode_state_f32(v_c)
            diff = (g_clean - m_f32).clamp(-1e18, 1e18)
            abs_d = torch.abs(diff)
            d_mem = (
                _temper_residual_torch(abs_d, v_f32, m_f32, inv_sqrt_bc2_prev, variance_temper, eps)
                if use_rtv
                else abs_d
            )
            v_new = v_f32.mul(beta2).addcmul(d_mem, d_mem, value=1.0 - beta2)
            beta1_sq = beta1 * beta1
            one_minus_beta1_sq = 1.0 - beta1_sq
            num = m_f32.mul(beta1_sq).add(g_clean, alpha=one_minus_beta1_sq)
            sigma_t = torch.sqrt(torch.clamp_min(v_new, 0.0)).mul(c1)
            den = torch.abs(m_f32).mul(beta1_sq).add(torch.abs(g_clean), alpha=one_minus_beta1_sq).add(abs_d, alpha=c2).add(sigma_t).add(eps)
            u = num / den
            _encode_state_from_f32(v_c, v_new, use_sr=use_sr, seed=seed_v, offset_base=offset, step_offset=weyl_v)
        else:
            beta1_sq = beta1 * beta1
            one_minus_beta1_sq = 1.0 - beta1_sq
            clm_m = m_f32.mul(beta1_sq).add(g_clean, alpha=one_minus_beta1_sq)
            diff = (g_clean - m_f32).clamp(-1e18, 1e18)
            clm_env = torch.abs(m_f32).mul(beta1_sq).add(torch.abs(g_clean), alpha=one_minus_beta1_sq).add(torch.abs(diff), alpha=lam).add(eps)
            u = clm_m / clm_env

        _encode_state_from_f32(m_c, m_new, use_sr=use_sr, seed=seed_m, offset_base=offset, step_offset=weyl_m)

        if cautious:
            m_active = u * g_clean > 0.0
            mask_sum_acc += float(m_active.sum().item())
            delta_theta = torch.where(m_active, u, torch.zeros_like(u)) * cautious_scale
        else:
            delta_theta = u

        step_val = lr * delta_theta
        p_ref = ref_c.float()
        if lr == 0.0:
            step_val = torch.zeros_like(step_val)
        elif use_bound:
            if is_triangle:
                b_i = bound_ratio * (torch.abs(p_ref) + bound_floor)
            else:
                b_i = bound_ratio * torch.hypot(p_ref, p_ref.new_full((), bound_floor))
            if has_fp16_cap and fp16_b_safe_ratio is not None and fp16_b_safe_floor is not None:
                b_i = torch.minimum(b_i, torch.clamp_min(torch.abs(p_ref) * fp16_b_safe_ratio, fp16_b_safe_floor))
            if is_triangle:
                step_val = _rational_bound_torch(step_val, b_i)
            else:
                step_val = b_i * _tanh_minimax_torch(step_val / torch.clamp_min(b_i, 1e-12))
        elif has_fp16_cap and fp16_b_safe_ratio is not None and fp16_b_safe_floor is not None:
            b_safe = torch.clamp_min(torch.abs(p_ref) * fp16_b_safe_ratio, fp16_b_safe_floor)
            if is_triangle:
                step_val = _rational_bound_torch(step_val, b_safe)
            else:
                step_val = b_safe * _tanh_minimax_torch(step_val / torch.clamp_min(b_safe, 1e-12))

        if has_master:
            _apply_master_update(ref_c, p_c, step_val, lr, weight_decay, cautious_wd)
        else:
            _sr_apply_step_val(
                p_c, step_val, lr, weight_decay, use_sr,
                seed=seed_p, offset_base=offset, step_offset=weyl_p,
                cautious_weight_decay=cautious_wd,
            )

    if cautious:
        m_bar = min(max(mask_sum_acc / max(float(n_elem), 1.0), cautious_clamp_min), 1.0)
        scratch[3] = cautious_ema_beta * scratch[3] + (1.0 - cautious_ema_beta) * (1.0 / m_bar)
        scratch[0].zero_()

    if not p.is_contiguous():
        p.copy_(p_work)
    if not exp_avg.is_contiguous():
        exp_avg.copy_(m_work)
    if is_dual and exp_avg_sq is not None and v_work is not None and not exp_avg_sq.is_contiguous():
        exp_avg_sq.copy_(v_work)
    if master_p is not None and not master_p.is_contiguous():
        master_p.copy_(ref_work)
