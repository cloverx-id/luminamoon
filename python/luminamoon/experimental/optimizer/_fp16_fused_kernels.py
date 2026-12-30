"""Triton CUDA and PyTorch eager kernels for ``LuminaVFP16FusedExperimental``.

Applies ``inv_grad_scale`` in FP32 registers before updating moments (keeping ``m`` and ``v``
in unscaled units across dynamic scale changes without writing back to FP16 grads),
preserves Bitwise-BF16 state promotion for ``float16`` parameters, and uses unified
coordinate bounds by default with an opt-in FP16 safety cap.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor

from luminamoon.optimizer.backends.triton.common import (
    HAS_TRITON,
    _derive_seeds_and_weyl_dual,
    _load_state_buffer,
    _lumina_post_step_ema_kernel,
    _store_param,
    _store_state_buffer,
    _triton_apply_wd,
    _triton_tanh_fast,
    _triton_temper_residual,
    tl,
    triton,
)
from luminamoon.optimizer.constants import EAGER_ELEM_CHUNK_SIZE
from luminamoon.optimizer.torch_ops import (
    _apply_master_update,
    _decode_state_f32,
    _encode_state_from_f32,
    _sr_apply_step_val,
    _tanh_minimax_torch,
    _temper_residual_torch,
)

if HAS_TRITON:

    @triton.jit(do_not_specialize=["seed", "step_i32", "shard_offset"])
    def _lumina_fp16_fused_scale_kernel(
        p_ptr, master_p_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, scratch_ptr,
        n_elements, beta1, beta2, c1, c2, lr, weight_decay, eps, inv_grad_scale,
        bound_ratio, bound_floor, fp16_b_safe_ratio, fp16_b_safe_floor,
        variance_temper, inv_sqrt_bc2_prev, seed, step_i32, shard_offset,
        dtype_mode: tl.constexpr, state_dtype_mode: tl.constexpr, use_sr: tl.constexpr,
        cautious: tl.constexpr, has_master: tl.constexpr, use_rtv: tl.constexpr,
        use_bound: tl.constexpr, has_fp16_cap: tl.constexpr, cautious_wd: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        prng_offsets = (offsets + shard_offset).to(tl.int32)
        mask = offsets < n_elements

        seed_m, seed_p, seed_v, weyl_m, weyl_v, weyl_p = _derive_seeds_and_weyl_dual(seed, step_i32)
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
        v = _load_state_buffer(exp_avg_sq_ptr, offsets, mask, state_dtype_mode)

        m_new = beta1 * m + (1.0 - beta1) * g
        clm_m = beta1 * m_new + (1.0 - beta1) * g
        diff = tl.maximum(tl.minimum(g - m_new, 1e18), -1e18)
        abs_d = tl.abs(diff)
        d_mem = _triton_temper_residual(abs_d, v, m, inv_sqrt_bc2_prev, variance_temper, eps) if use_rtv else abs_d
        v_new = beta2 * v + (1.0 - beta2) * (d_mem * d_mem)

        sigma = tl.sqrt(tl.maximum(v_new, 0.0)) * c1 + c2
        u = _triton_tanh_fast(clm_m / tl.maximum(sigma, 1e-12))
        m_mask = tl.where((u * g) > 0.0, 1.0, 0.0)

        _store_state_buffer(exp_avg_ptr, offsets, prng_offsets, m_new, mask, seed_m, weyl_m, state_dtype_mode, use_sr)
        _store_state_buffer(exp_avg_sq_ptr, offsets, prng_offsets, v_new, mask, seed_v, weyl_v, state_dtype_mode, use_sr)

        step_val = lr * ((u * m_mask) * cautious_scale if cautious else u)
        if use_bound:
            abs_p = tl.abs(p_init)
            hi = tl.maximum(abs_p, bound_floor)
            lo = tl.minimum(abs_p, bound_floor)
            ratio = tl.where(hi > 0.0, lo / tl.where(hi > 0.0, hi, 1.0), 0.0)
            b_i = bound_ratio * (hi * tl.sqrt(1.0 + ratio * ratio))
            if has_fp16_cap:
                b_i = tl.minimum(b_i, tl.maximum(abs_p * fp16_b_safe_ratio, fp16_b_safe_floor))
            step_val = b_i * _triton_tanh_fast(step_val / tl.maximum(b_i, 1e-12))
        elif has_fp16_cap:
            b_safe = tl.maximum(tl.abs(p_init) * fp16_b_safe_ratio, fp16_b_safe_floor)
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
    p: Tensor, master_p: Optional[Tensor], grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, scratch: Tensor,
    beta1: float, beta2: float, c1: float, c2: float, lr: float, weight_decay: float, eps: float,
    inv_grad_scale: float, bound: bool, bound_ratio: float, bound_floor: float,
    fp16_b_safe_ratio: Optional[float], fp16_b_safe_floor: Optional[float],
    use_rtv: bool, variance_temper: float, inv_sqrt_bc2_prev: float, use_sr: bool,
    cautious: bool, cautious_ema_beta: float, cautious_clamp_min: float, cautious_wd: bool,
    seed: int, step_num: int, shard_offset: int = 0,
) -> None:
    if not HAS_TRITON or _lumina_fp16_fused_scale_kernel is None:
        raise RuntimeError("Triton CUDA backend is unavailable for launch_triton_fp16_fused_scale_step.")
    n_elements = p.numel()
    if n_elements == 0:
        return

    dtype_mode = _dtype_mode_code(p.dtype)
    state_dtype_mode = _dtype_mode_code(exp_avg.dtype)
    has_master = master_p is not None
    use_bound = bool(bound and bound_ratio > 0.0)
    has_fp16_cap = bool(dtype_mode == 2 and fp16_b_safe_ratio is not None and fp16_b_safe_floor is not None)
    cap_ratio = float(fp16_b_safe_ratio) if has_fp16_cap and fp16_b_safe_ratio is not None else 0.0
    cap_floor = float(fp16_b_safe_floor) if has_fp16_cap and fp16_b_safe_floor is not None else 1.0

    block_size = 1024
    _lumina_fp16_fused_scale_kernel[(triton.cdiv(n_elements, block_size),)](
        p, master_p if has_master else p, grad, exp_avg, exp_avg_sq, scratch,
        n_elements, beta1, beta2, c1, c2, lr, weight_decay, eps, inv_grad_scale,
        bound_ratio, bound_floor, cap_ratio, cap_floor, variance_temper, inv_sqrt_bc2_prev,
        seed, step_num, shard_offset,
        dtype_mode=dtype_mode, state_dtype_mode=state_dtype_mode, use_sr=use_sr,
        cautious=cautious, has_master=has_master, use_rtv=use_rtv,
        use_bound=use_bound, has_fp16_cap=has_fp16_cap, cautious_wd=cautious_wd,
        BLOCK_SIZE=block_size,
    )
    if cautious:
        _lumina_post_step_ema_kernel[(1,)](
            scratch, float(n_elements), lr, cautious_clamp_min, cautious_ema_beta,
            bound_mode=0, bound_ratio=bound_ratio, cautious=True, is_triangle=False,
        )


def step_eager_fp16_fused_scale(
    *,
    p: Tensor, master_p: Optional[Tensor], grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, scratch: Tensor,
    beta1: float, beta2: float, c1: float, c2: float, lr: float, weight_decay: float, eps: float,
    inv_grad_scale: float, bound: bool, bound_ratio: float, bound_floor: float,
    fp16_b_safe_ratio: Optional[float], fp16_b_safe_floor: Optional[float],
    use_rtv: bool, variance_temper: float, inv_sqrt_bc2_prev: float, use_sr: bool,
    cautious: bool, cautious_ema_beta: float, cautious_clamp_min: float, cautious_wd: bool,
    seed: int, step_num: int, chunk_size: int = EAGER_ELEM_CHUNK_SIZE,
) -> None:
    n_elem = p.numel()
    has_master = master_p is not None
    p_work = p if p.is_contiguous() else p.contiguous()
    g_work = grad if grad.is_contiguous() else grad.contiguous()
    m_work = exp_avg if exp_avg.is_contiguous() else exp_avg.contiguous()
    v_work = exp_avg_sq if exp_avg_sq.is_contiguous() else exp_avg_sq.contiguous()
    ref_work = (master_p if master_p.is_contiguous() else master_p.contiguous()) if master_p is not None else p_work

    flat_p, flat_g = p_work.view(-1), g_work.view(-1)
    flat_m, flat_v, flat_ref = m_work.view(-1), v_work.view(-1), ref_work.view(-1)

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

    for offset in range(0, n_elem, chunk_size):
        end = min(offset + chunk_size, n_elem)
        p_c, g_c = flat_p[offset:end], flat_g[offset:end]
        m_c, v_c, ref_c = flat_m[offset:end], flat_v[offset:end], flat_ref[offset:end]

        g_unscaled = g_c.float() * inv_grad_scale
        valid_g = torch.isfinite(g_unscaled) & (torch.abs(g_unscaled) < 1.0e38)
        g_clean = torch.where(valid_g, g_unscaled.clamp(-1e18, 1e18), torch.zeros_like(g_unscaled))

        m_f32 = _decode_state_f32(m_c)
        v_f32 = _decode_state_f32(v_c)
        m_new = m_f32.mul(beta1).add(g_clean, alpha=1.0 - beta1)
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

        _encode_state_from_f32(m_c, m_new, use_sr=use_sr, seed=seed_m, offset_base=offset, step_offset=weyl_m)
        _encode_state_from_f32(v_c, v_new, use_sr=use_sr, seed=seed_v, offset_base=offset, step_offset=weyl_v)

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
            b_i = bound_ratio * torch.hypot(p_ref, p_ref.new_full((), bound_floor))
            if has_fp16_cap and fp16_b_safe_ratio is not None and fp16_b_safe_floor is not None:
                b_i = torch.minimum(b_i, torch.clamp_min(torch.abs(p_ref) * fp16_b_safe_ratio, fp16_b_safe_floor))
            step_val = b_i * _tanh_minimax_torch(step_val / torch.clamp_min(b_i, 1e-12))
        elif has_fp16_cap and fp16_b_safe_ratio is not None and fp16_b_safe_floor is not None:
            b_safe = torch.clamp_min(torch.abs(p_ref) * fp16_b_safe_ratio, fp16_b_safe_floor)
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
    if not exp_avg_sq.is_contiguous():
        exp_avg_sq.copy_(v_work)
    if master_p is not None and not master_p.is_contiguous():
        master_p.copy_(ref_work)
