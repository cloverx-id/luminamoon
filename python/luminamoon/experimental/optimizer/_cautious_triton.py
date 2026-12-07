from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
from torch import Tensor

from ...optimizer.backends.fsdp import sync_fsdp_scratch
from ...optimizer.backends.triton.common import (
    HAS_TRITON,
    _derive_seeds_and_weyl_dual,
    _derive_seeds_and_weyl_single,
    _load_state_buffer,
    _store_param,
    _store_state_buffer,
    _triton_apply_rpm,
    _triton_apply_step_bounds,
    _triton_apply_wd,
    _triton_radial_scale,
    _triton_tanh_fast,
    _triton_temper_defect,
    tl,
    triton,
)
from ...optimizer.backends.triton.launchers import block_config, dtype_mode_code
from ...optimizer.config import StepOptions
from ...optimizer.torch_ops import _get_device_context


def is_triton_momentum_only_available(tensor: Optional[Tensor] = None) -> bool:
    if not (HAS_TRITON and triton is not None and torch.cuda.is_available()):
        return False
    if hasattr(torch, "are_deterministic_algorithms_enabled") and torch.are_deterministic_algorithms_enabled():
        return False
    if tensor is not None and not tensor.is_cuda:
        return False
    return True


if HAS_TRITON:

    @triton.jit
    def _mom_only_pass1_mask_kernel(
        grad_ptr, exp_avg_ptr, scratch_ptr, n_elements, beta1, eps,
        state_dtype_mode: tl.constexpr, use_rpm: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        g = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        is_finite_g = (g == g) & (g < 1e38) & (g > -1e38)
        g = tl.where(is_finite_g, tl.maximum(tl.minimum(g, 1e18), -1e18), 0.0)
        m = _load_state_buffer(exp_avg_ptr, offsets, mask, state_dtype_mode)
        if use_rpm:
            m = _triton_apply_rpm(m, g, beta1, eps, BLOCK_SIZE)

        aligned = ((m > 0.0) & (g > 0.0)) | ((m < 0.0) & (g < 0.0))
        m_mask = tl.where(aligned, 1.0, 0.0)
        tl.atomic_add(scratch_ptr + 0, tl.sum(tl.where(mask, m_mask, 0.0), axis=0))

    @triton.jit
    def _mom_only_pass1_radial_kernel(
        p_ptr, master_p_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, scratch_ptr,
        n_elements, total_elements, beta1, beta2, c1, c2, eps, lam, clamp_min,
        variance_temper, inv_sqrt_bc2_prev,
        state_dtype_mode: tl.constexpr, has_master: tl.constexpr, is_dual: tl.constexpr,
        is_triangle: tl.constexpr, is_step1: tl.constexpr, use_rtv: tl.constexpr,
        use_rpm: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        if is_step1:
            cautious_scale = 1.0
        else:
            mask_sum = tl.load(scratch_ptr + 0)
            m_bar = tl.minimum(tl.maximum(mask_sum / total_elements, clamp_min), 1.0)
            cautious_scale = 1.0 / m_bar

        g = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        is_finite_g = (g == g) & (g < 1e38) & (g > -1e38)
        g = tl.where(is_finite_g, tl.maximum(tl.minimum(g, 1e18), -1e18), 0.0)
        m = _load_state_buffer(exp_avg_ptr, offsets, mask, state_dtype_mode)
        if use_rpm:
            m = _triton_apply_rpm(m, g, beta1, eps, BLOCK_SIZE)

        m_new = beta1 * m + (1.0 - beta1) * g
        aligned = ((m > 0.0) & (g > 0.0)) | ((m < 0.0) & (g < 0.0))
        if is_step1:
            m_eff = m
        else:
            m_scaled = tl.maximum(tl.minimum(m * cautious_scale, 1e18), -1e18)
            m_eff = tl.where(aligned, m_scaled, 0.0)

        beta1_sq = beta1 * beta1
        one_minus_b1_sq = 1.0 - beta1_sq
        clm_num = beta1_sq * m_eff + one_minus_b1_sq * g

        if is_dual:
            v = _load_state_buffer(exp_avg_sq_ptr, offsets, mask, state_dtype_mode)
            diff_ref = m if is_triangle else m_new
            diff = tl.maximum(tl.minimum(g - diff_ref, 1e18), -1e18)
            abs_d = tl.abs(diff)
            if use_rtv:
                d_mem = _triton_temper_defect(abs_d, v, m, inv_sqrt_bc2_prev, variance_temper, eps)
            else:
                d_mem = abs_d
            v_new = beta2 * v + (1.0 - beta2) * (d_mem * d_mem)
            if is_triangle:
                den = (
                    beta1_sq * tl.abs(m_eff)
                    + one_minus_b1_sq * tl.abs(g)
                    + c2 * abs_d
                    + tl.sqrt(tl.maximum(v_new, 0.0)) * c1
                    + eps
                )
                u_eff = clm_num / den
            else:
                sigma = tl.sqrt(tl.maximum(v_new, 0.0)) * c1 + c2
                u_eff = _triton_tanh_fast(clm_num / tl.maximum(sigma, 1e-12))
        else:
            diff = tl.maximum(tl.minimum(g - m, 1e18), -1e18)
            den = beta1_sq * tl.abs(m_eff) + one_minus_b1_sq * tl.abs(g) + lam * tl.abs(diff) + eps
            u_eff = clm_num / den

        if has_master:
            p_init = tl.load(master_p_ptr + offsets, mask=mask, other=0.0)
        else:
            p_init = tl.load(p_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        tl.atomic_add(scratch_ptr + 1, tl.sum(tl.where(mask, u_eff * u_eff, 0.0), axis=0))
        tl.atomic_add(scratch_ptr + 2, tl.sum(tl.where(mask, p_init * p_init, 0.0), axis=0))

    @triton.jit(do_not_specialize=["seed", "step_i32", "shard_offset"])
    def _mom_only_step_kernel(
        p_ptr, master_p_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, scratch_ptr,
        n_elements, total_elements, beta1, beta2, c1, c2, lr, weight_decay, eps, lam, clamp_min,
        bound_mode: tl.constexpr, bound_ratio, bound_floor, variance_temper, inv_sqrt_bc2_prev,
        seed, step_i32, shard_offset,
        dtype_mode: tl.constexpr, state_dtype_mode: tl.constexpr, use_sr: tl.constexpr,
        has_master: tl.constexpr, is_dual: tl.constexpr, is_triangle: tl.constexpr,
        is_single_pass: tl.constexpr, is_step1: tl.constexpr, use_rtv: tl.constexpr,
        use_rpm: tl.constexpr, cautious_wd: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        prng_offsets = (offsets + shard_offset).to(tl.int32)
        mask = offsets < n_elements

        if is_dual:
            seed_m, seed_p, seed_v, weyl_m, weyl_v, weyl_p = _derive_seeds_and_weyl_dual(seed, step_i32)
        else:
            seed_m, seed_p, weyl_m, weyl_p = _derive_seeds_and_weyl_single(seed, step_i32)
            seed_v, weyl_v = seed_m, weyl_m

        if is_step1:
            cautious_scale = 1.0
        elif is_single_pass:
            cautious_scale = tl.load(scratch_ptr + 3)
        else:
            mask_sum = tl.load(scratch_ptr + 0)
            m_bar = tl.minimum(tl.maximum(mask_sum / total_elements, clamp_min), 1.0)
            cautious_scale = 1.0 / m_bar

        if bound_mode == 1:
            if is_single_pass:
                bound_scale = tl.load(scratch_ptr + 4)
            else:
                u_sq_sum = tl.load(scratch_ptr + 1)
                p_sq_sum = tl.load(scratch_ptr + 2)
                norm_p = tl.sqrt(tl.maximum(p_sq_sum, 0.0))
                norm_u = tl.sqrt(tl.maximum(u_sq_sum, 0.0))
                radius = tl.maximum(bound_ratio * tl.maximum(norm_p, 1.0), 1e-12)
                bound_scale = _triton_radial_scale((lr * norm_u) / radius, is_triangle)
        else:
            bound_scale = 1.0

        if has_master:
            p_init = tl.load(master_p_ptr + offsets, mask=mask, other=0.0)
        else:
            p_init = tl.load(p_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        g = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        is_finite_g = (g == g) & (g < 1e38) & (g > -1e38)
        g = tl.where(is_finite_g, tl.maximum(tl.minimum(g, 1e18), -1e18), 0.0)
        m = _load_state_buffer(exp_avg_ptr, offsets, mask, state_dtype_mode)
        if use_rpm:
            m = _triton_apply_rpm(m, g, beta1, eps, BLOCK_SIZE)

        m_new = beta1 * m + (1.0 - beta1) * g
        aligned = ((m > 0.0) & (g > 0.0)) | ((m < 0.0) & (g < 0.0))
        if is_step1:
            m_eff = m
        else:
            m_scaled = tl.maximum(tl.minimum(m * cautious_scale, 1e18), -1e18)
            m_eff = tl.where(aligned, m_scaled, 0.0)

        beta1_sq = beta1 * beta1
        one_minus_b1_sq = 1.0 - beta1_sq
        clm_num = beta1_sq * m_eff + one_minus_b1_sq * g

        if is_dual:
            v = _load_state_buffer(exp_avg_sq_ptr, offsets, mask, state_dtype_mode)
            diff_ref = m if is_triangle else m_new
            diff = tl.maximum(tl.minimum(g - diff_ref, 1e18), -1e18)
            abs_d = tl.abs(diff)
            if use_rtv:
                d_mem = _triton_temper_defect(abs_d, v, m, inv_sqrt_bc2_prev, variance_temper, eps)
            else:
                d_mem = abs_d
            v_new = beta2 * v + (1.0 - beta2) * (d_mem * d_mem)
            if is_triangle:
                den = (
                    beta1_sq * tl.abs(m_eff)
                    + one_minus_b1_sq * tl.abs(g)
                    + c2 * abs_d
                    + tl.sqrt(tl.maximum(v_new, 0.0)) * c1
                    + eps
                )
                u_eff = clm_num / den
            else:
                sigma = tl.sqrt(tl.maximum(v_new, 0.0)) * c1 + c2
                u_eff = _triton_tanh_fast(clm_num / tl.maximum(sigma, 1e-12))
            _store_state_buffer(exp_avg_ptr, offsets, prng_offsets, m_new, mask, seed_m, weyl_m, state_dtype_mode, use_sr)
            _store_state_buffer(exp_avg_sq_ptr, offsets, prng_offsets, v_new, mask, seed_v, weyl_v, state_dtype_mode, use_sr)
        else:
            diff = tl.maximum(tl.minimum(g - m, 1e18), -1e18)
            den = beta1_sq * tl.abs(m_eff) + one_minus_b1_sq * tl.abs(g) + lam * tl.abs(diff) + eps
            u_eff = clm_num / den
            _store_state_buffer(exp_avg_ptr, offsets, prng_offsets, m_new, mask, seed_m, weyl_m, state_dtype_mode, use_sr)

        step_val = _triton_apply_step_bounds(
            lr * u_eff, p_init, bound_ratio, bound_floor, bound_scale, bound_mode, dtype_mode, is_triangle
        )
        # Keep lr == 0.0 and non-finite step clamping branchless for sm_75 Triton MLIR lowering.
        is_finite_step = (step_val == step_val) & (step_val < 3.4028235e38) & (step_val > -3.4028235e38)
        step_val = tl.where((lr != 0.0) & is_finite_step, step_val, 0.0)

        p_dec = _triton_apply_wd(p_init, step_val, lr, weight_decay, cautious_wd)
        p_updated = p_dec - step_val

        if has_master:
            tl.store(master_p_ptr + offsets, p_updated, mask=mask)
            _store_param(p_ptr, offsets, prng_offsets, p_updated, mask, seed_p, weyl_p, dtype_mode, False)
        else:
            _store_param(p_ptr, offsets, prng_offsets, p_updated, mask, seed_p, weyl_p, dtype_mode, use_sr)

        if is_single_pass:
            m_mask = tl.where(aligned, 1.0, 0.0)
            tl.atomic_add(scratch_ptr + 0, tl.sum(tl.where(mask, m_mask, 0.0), axis=0))
            if bound_mode == 1:
                tl.atomic_add(scratch_ptr + 1, tl.sum(tl.where(mask, u_eff * u_eff, 0.0), axis=0))
                tl.atomic_add(scratch_ptr + 2, tl.sum(tl.where(mask, p_init * p_init, 0.0), axis=0))
        else:
            if pid == 0:
                tl.store(scratch_ptr + 3, cautious_scale)
                if bound_mode == 1:
                    tl.store(scratch_ptr + 4, bound_scale)

    @triton.jit
    def _mom_only_post_step_ema_kernel(
        scratch_ptr, total_elements, lr, clamp_min, ema_decay,
        bound_mode: tl.constexpr, bound_ratio, is_triangle: tl.constexpr,
    ):
        if tl.program_id(axis=0) == 0:
            mask_sum = tl.load(scratch_ptr + 0)
            m_bar = tl.minimum(tl.maximum(mask_sum / total_elements, clamp_min), 1.0)
            target_c = 1.0 / m_bar
            old_c = tl.load(scratch_ptr + 3)
            tl.store(scratch_ptr + 3, ema_decay * old_c + (1.0 - ema_decay) * target_c)

            if bound_mode == 1:
                u_sq_sum = tl.load(scratch_ptr + 1)
                p_sq_sum = tl.load(scratch_ptr + 2)
                norm_p = tl.sqrt(tl.maximum(p_sq_sum, 0.0))
                # u_eff already includes cautious_scale inside m_eff, so do not multiply by cautious_scale again.
                norm_u = tl.sqrt(tl.maximum(u_sq_sum, 0.0))
                radius = tl.maximum(bound_ratio * tl.maximum(norm_p, 1.0), 1e-12)
                target_b = _triton_radial_scale((lr * norm_u) / radius, is_triangle)
                old_b = tl.load(scratch_ptr + 4)
                gamma_eff = tl.where(target_b < old_b, tl.minimum(ema_decay, 0.10), ema_decay)
                tl.store(scratch_ptr + 4, gamma_eff * old_b + (1.0 - gamma_eff) * target_b)

            tl.store(scratch_ptr + 0, 0.0)
            tl.store(scratch_ptr + 1, 0.0)
            tl.store(scratch_ptr + 2, 0.0)
            tl.store(scratch_ptr + 5, 0.0)

else:
    _mom_only_pass1_mask_kernel: Any = None
    _mom_only_pass1_radial_kernel: Any = None
    _mom_only_step_kernel: Any = None
    _mom_only_post_step_ema_kernel: Any = None


def step_momentum_only_triton_param(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Optional[Tensor],
    ref_p: Tensor,
    sc: Tensor,
    opts: StepOptions,
    step: int,
    *,
    param_idx: int,
    process_groups: Tuple[Any, ...] = (None,),
    shard_offset: int = 0,
) -> None:
    n_elem = p.numel()
    if n_elem == 0:
        return
    if not is_triton_momentum_only_available(p):
        raise RuntimeError("Triton momentum-only kernel requires CUDA, Triton, and non-deterministic mode.")

    has_master = ref_p is not p
    p_work = p if p.is_contiguous() else p.contiguous()
    g_work = grad if grad.is_contiguous() else grad.contiguous()
    m_work = exp_avg if exp_avg.is_contiguous() else exp_avg.contiguous()
    v_work = (
        (exp_avg_sq if exp_avg_sq.is_contiguous() else exp_avg_sq.contiguous())
        if (opts.is_dual and exp_avg_sq is not None)
        else m_work
    )
    ref_work = (ref_p if ref_p.is_contiguous() else ref_p.contiguous()) if has_master else p_work

    dt_mode = dtype_mode_code(p_work.dtype)
    s_dt_mode = dtype_mode_code(m_work.dtype)
    if opts.is_dual and exp_avg_sq is not None and exp_avg_sq.dtype != m_work.dtype:
        raise ValueError(
            f"Triton momentum-only kernel requires exp_avg_sq dtype ({exp_avg_sq.dtype}) "
            f"to match exp_avg dtype ({m_work.dtype})."
        )
    b_size, n_warps = block_config(n_elem)
    grid = (triton.cdiv(n_elem, b_size),)
    c1, c2 = opts.dual_coefficients(step) if opts.is_dual else (0.0, 0.0)
    use_rtv = opts.use_rtv(step)
    inv_sqrt_bc2_prev = opts.inv_sqrt_bc2_prev(step)
    seed_m = (opts.seed + param_idx * 10007) & 0x7FFFFFFF
    step_i32 = max(int(step), 1)
    is_step1 = step_i32 == 1
    use_single_pass = opts.fused_single_pass and not is_step1
    total_el = float(n_elem)

    with _get_device_context(p_work.device):
        sc[:3].zero_()
        if not use_single_pass:
            if not is_step1:
                _mom_only_pass1_mask_kernel[grid](
                    g_work, m_work, sc, n_elem, opts.beta1, opts.eps,
                    s_dt_mode, opts.use_rpm, b_size, num_warps=n_warps,
                )
                if opts.fsdp_sync:
                    total_el = sync_fsdp_scratch(sc, n_elem, process_groups=process_groups)
            if opts.bound_mode == 1:
                saved_mask = sc[0].clone() if (opts.fsdp_sync and not is_step1) else None
                _mom_only_pass1_radial_kernel[grid](
                    p_work, ref_work, g_work, m_work, v_work, sc,
                    n_elem, total_el, opts.beta1, opts.beta2, c1, c2, opts.eps, opts.lam,
                    opts.clamp_min, opts.variance_temper, inv_sqrt_bc2_prev,
                    s_dt_mode, has_master, opts.is_dual, opts.is_triangle, is_step1,
                    use_rtv, opts.use_rpm, b_size, num_warps=n_warps,
                )
                if opts.fsdp_sync:
                    sc[0].zero_()
                    sync_fsdp_scratch(sc, n_elem, process_groups=process_groups)
                    if saved_mask is not None:
                        sc[0].copy_(saved_mask)

        _mom_only_step_kernel[grid](
            p_work, ref_work, g_work, m_work, v_work, sc,
            n_elem, total_el, opts.beta1, opts.beta2, c1, c2, opts.lr, opts.weight_decay,
            opts.eps, opts.lam, opts.clamp_min,
            opts.bound_mode, opts.bound_ratio, opts.bound_floor,
            opts.variance_temper, inv_sqrt_bc2_prev,
            seed_m, step_i32, shard_offset,
            dt_mode, s_dt_mode, opts.use_sr, has_master, opts.is_dual, opts.is_triangle,
            use_single_pass, is_step1, use_rtv, opts.use_rpm, opts.cautious_weight_decay,
            b_size, num_warps=n_warps,
        )

        if use_single_pass:
            if opts.fsdp_sync:
                total_el = sync_fsdp_scratch(sc, n_elem, process_groups=process_groups)
            _mom_only_post_step_ema_kernel[(1,)](
                sc, total_el, opts.lr, opts.clamp_min, opts.ema_decay,
                opts.bound_mode, opts.bound_ratio, opts.is_triangle, num_warps=1,
            )
        else:
            sc[:3].zero_()
            sc[5].zero_()

    if not p.is_contiguous():
        p.copy_(p_work)
    if not exp_avg.is_contiguous():
        exp_avg.copy_(m_work)
    if opts.is_dual and exp_avg_sq is not None and not exp_avg_sq.is_contiguous():
        exp_avg_sq.copy_(v_work)
    if has_master and not ref_p.is_contiguous():
        ref_p.copy_(ref_work)
