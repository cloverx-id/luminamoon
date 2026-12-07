from __future__ import annotations

from dataclasses import replace
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from ...optimizer.backends.fsdp import (
    prepare_fsdp_local_views,
    radial_scale_scalar,
    sync_fsdp_scratch,
)
from ...optimizer.backends.probe import backend_unavailable_message, probe_triton_runtime
from ...optimizer.backends.triton.common import HAS_TRITON
from ...optimizer.config import StepOptions
from ...optimizer.constants import EAGER_ELEM_CHUNK_SIZE
from ...optimizer.torch_ops import (
    _apply_bound_scalar,
    _apply_master_update,
    _apply_rpm_torch,
    _decode_state_f32,
    _encode_state_from_f32,
    _sr_apply_step_val,
    _tanh_pade_torch,
    _temper_belief_defect_torch,
)
from ._cautious_triton import step_momentum_only_triton_param

logger = logging.getLogger("LuminaV.Experimental")


def strict_sign_aligned(a: Tensor, b: Tensor) -> Tensor:
    # Direct sign comparison avoids FP32 product underflow to 0.0 on small aligned gradients.
    return ((a > 0.0) & (b > 0.0)) | ((a < 0.0) & (b < 0.0))


def _sanitize_grad_and_momentum(g_c: Tensor, m_c: Tensor, opts: StepOptions) -> Tuple[Tensor, Tensor]:
    g_f32 = g_c.float()
    valid_g = torch.isfinite(g_f32) & (torch.abs(g_f32) < 1.0e38)
    g_clean = torch.where(valid_g, g_f32.clamp(-1.0e18, 1.0e18), torch.zeros_like(g_f32))
    m_f32 = _decode_state_f32(m_c)
    if opts.use_rpm:
        m_f32 = _apply_rpm_torch(m_f32, g_clean, opts.beta1, opts.eps)
    return g_clean, m_f32


def _compute_momentum_only_chunk(
    g_c: Tensor,
    m_c: Tensor,
    v_c: Optional[Tensor],
    opts: StepOptions,
    step: int,
    c1: float,
    c2: float,
    use_rtv: bool,
    inv_sqrt_bc2_prev: float,
    cautious_scale: float,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
    g_clean, m_f32 = _sanitize_grad_and_momentum(g_c, m_c, opts)
    m_new = m_f32.mul(opts.beta1).add(g_clean, alpha=1.0 - opts.beta1)
    mask_m = strict_sign_aligned(m_f32, g_clean)
    if step == 1:
        m_eff = m_f32
    else:
        # Clamp scaled momentum to [-1e18, 1e18] so extreme clamp_min does not produce Inf/Inf = NaN.
        m_scaled = (m_f32 * cautious_scale).clamp(-1.0e18, 1.0e18)
        m_eff = torch.where(mask_m, m_scaled, torch.zeros_like(m_f32))

    beta1_sq = opts.beta1 * opts.beta1
    one_minus_b1_sq = 1.0 - beta1_sq
    clm_num = m_eff.mul(beta1_sq).add(g_clean, alpha=one_minus_b1_sq)

    if opts.is_dual:
        assert v_c is not None
        v_f32 = _decode_state_f32(v_c)
        diff = (g_clean - (m_f32 if opts.is_t2 else m_new)).clamp(-1.0e18, 1.0e18)
        abs_d = torch.abs(diff)
        d_mem = (
            _temper_belief_defect_torch(
                abs_d, v_f32, m_f32, inv_sqrt_bc2_prev, opts.variance_temper, opts.eps
            )
            if use_rtv
            else abs_d
        )
        v_new = v_f32.mul(opts.beta2).addcmul(d_mem, d_mem, value=1.0 - opts.beta2)
        if opts.is_t2:
            # Use |m_eff| in the triangle envelope so |u| < 1 still holds under cautious scaling.
            den = (
                torch.abs(m_eff)
                .mul(beta1_sq)
                .add(torch.abs(g_clean), alpha=one_minus_b1_sq)
                .add_(abs_d.mul(c2))
                .add_(v_new.clamp_min(0.0).sqrt().mul(c1))
                .add_(opts.eps)
            )
            u_eff = clm_num / den
        else:
            sigma = v_new.clamp_min(0.0).sqrt().mul(c1).add(c2)
            u_eff = _tanh_pade_torch(clm_num / sigma.clamp_min(1.0e-12))
        return u_eff, mask_m, m_new, v_new

    diff = (g_clean - m_f32).clamp(-1.0e18, 1.0e18)
    den = (
        torch.abs(m_eff)
        .mul(beta1_sq)
        .add(torch.abs(g_clean), alpha=one_minus_b1_sq)
        .add_(torch.abs(diff).mul(opts.lam))
        .add_(opts.eps)
    )
    u_eff = clm_num / den
    return u_eff, mask_m, m_new, None


def _compute_norm_p(p_sq_sum: float, flat_ref: Tensor, fsdp_sync: bool) -> float:
    if math.isinf(p_sq_sum) and not fsdp_sync:
        return float(torch.linalg.vector_norm(flat_ref.double()).item())
    return math.sqrt(max(p_sq_sum, 0.0))


def _sync_empty_fsdp_momentum_only_shard(
    sc: Tensor,
    step: int,
    opts: StepOptions,
    process_groups: Tuple[Any, ...] = (None,),
) -> None:
    """Match momentum-only FSDP collective count and radial scaling on empty/inactive shards."""
    use_single_pass = opts.fused_single_pass and step > 1
    sc[:3].zero_()
    sc[5].zero_()

    if use_single_pass:
        total_el = sync_fsdp_scratch(sc, 0, process_groups=process_groups)
        m_bar = max(min(float(sc[0].item()) / max(total_el, 1.0), 1.0), opts.clamp_min)
        target_c = 1.0 / m_bar
        sc[3] = opts.ema_decay * float(sc[3].item()) + (1.0 - opts.ema_decay) * target_c
        if opts.bound_mode == 1:
            norm_p = math.sqrt(max(float(sc[2].item()), 0.0))
            norm_u = math.sqrt(max(float(sc[1].item()), 0.0))
            radius = max(opts.bound_ratio * max(norm_p, 1.0), 1.0e-12)
            target_b = radial_scale_scalar((opts.lr * norm_u) / radius, opts.is_triangle)
            old_b = float(sc[4].item())
            gamma_eff = min(opts.ema_decay, 0.10) if target_b < old_b else opts.ema_decay
            sc[4] = gamma_eff * old_b + (1.0 - gamma_eff) * target_b
    else:
        if step == 1:
            sc[3] = 1.0
        else:
            total_el = sync_fsdp_scratch(sc, 0, process_groups=process_groups)
            m_bar = max(min(float(sc[0].item()) / max(total_el, 1.0), 1.0), opts.clamp_min)
            sc[3] = 1.0 / m_bar
        if opts.bound_mode == 1:
            sc[:3].zero_()
            sync_fsdp_scratch(sc, 0, process_groups=process_groups)
            norm_p = math.sqrt(max(float(sc[2].item()), 0.0))
            norm_u = math.sqrt(max(float(sc[1].item()), 0.0))
            radius = max(opts.bound_ratio * max(norm_p, 1.0), 1.0e-12)
            sc[4] = radial_scale_scalar((opts.lr * norm_u) / radius, opts.is_triangle)

    sc[:3].zero_()
    sc[5].zero_()


def step_momentum_only_param(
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
    chunk_size: int = EAGER_ELEM_CHUNK_SIZE,
) -> None:
    n_elem = p.numel()
    if n_elem == 0:
        return
    has_master = ref_p is not p
    c1, c2 = opts.dual_coefficients(step) if opts.is_dual else (0.0, 0.0)
    use_rtv = opts.use_rtv(step)
    inv_sqrt_bc2_prev = opts.inv_sqrt_bc2_prev(step)

    p_work = p if p.is_contiguous() else p.contiguous()
    g_work = grad if grad.is_contiguous() else grad.contiguous()
    m_work = exp_avg if exp_avg.is_contiguous() else exp_avg.contiguous()
    v_work = (
        (exp_avg_sq if exp_avg_sq.is_contiguous() else exp_avg_sq.contiguous())
        if (opts.is_dual and exp_avg_sq is not None)
        else None
    )
    ref_work = (ref_p if ref_p.is_contiguous() else ref_p.contiguous()) if has_master else p_work
    flat_p, flat_g, flat_m = p_work.view(-1), g_work.view(-1), m_work.view(-1)
    flat_v = v_work.view(-1) if v_work is not None else None
    flat_ref = ref_work.view(-1)

    safe_step = max(step, 1)
    seed_m = (opts.seed + param_idx * 10007) & 0x7FFFFFFF
    seed_p = (seed_m + 0x55555555) & 0x7FFFFFFF
    seed_v = (seed_m + 0x2A6D365B) & 0x7FFFFFFF
    weyl_m = (safe_step * 0x6A09E667) & 0xFFFFFFFF
    weyl_v = (safe_step * 0xBB67AE85) & 0xFFFFFFFF
    weyl_p = (safe_step * 0x9E3779B9) & 0xFFFFFFFF

    use_single_pass = opts.fused_single_pass and step > 1

    if use_single_pass:
        cautious_scale = float(sc[3].item())
        bound_scale = float(sc[4].item()) if opts.bound_mode == 1 else 1.0
    else:
        if step == 1:
            # At step 1, m_prev is identically zero; keep target cautious scale neutral at 1.0.
            cautious_scale = 1.0
            sc[3] = 1.0
        else:
            mask_sum = 0.0
            for offset in range(0, n_elem, chunk_size):
                end = min(offset + chunk_size, n_elem)
                g_clean, m_f32 = _sanitize_grad_and_momentum(flat_g[offset:end], flat_m[offset:end], opts)
                mask_sum += float(strict_sign_aligned(m_f32, g_clean).sum().item())
            sc[:3].zero_()
            sc[0] = mask_sum
            total_el = sync_fsdp_scratch(sc, n_elem, process_groups=process_groups) if opts.fsdp_sync else float(n_elem)
            m_bar = max(min(float(sc[0].item()) / max(total_el, 1.0), 1.0), opts.clamp_min)
            cautious_scale = 1.0 / m_bar
            sc[3] = cautious_scale

        bound_scale = 1.0
        if opts.bound_mode == 1:
            u_sq_sum = p_sq_sum = 0.0
            for offset in range(0, n_elem, chunk_size):
                end = min(offset + chunk_size, n_elem)
                u_eff, _, _, _ = _compute_momentum_only_chunk(
                    flat_g[offset:end], flat_m[offset:end],
                    flat_v[offset:end] if flat_v is not None else None,
                    opts, step, c1, c2, use_rtv, inv_sqrt_bc2_prev, cautious_scale,
                )
                u_sq_sum += float(torch.sum(u_eff * u_eff).item())
                p_sq_sum += float(torch.sum(flat_ref[offset:end].float() ** 2).item())
            sc[:3].zero_()
            sc[1] = u_sq_sum
            sc[2] = p_sq_sum
            if opts.fsdp_sync:
                sync_fsdp_scratch(sc, n_elem, process_groups=process_groups)
            norm_p = _compute_norm_p(float(sc[2].item()), flat_ref, opts.fsdp_sync)
            norm_u = math.sqrt(max(float(sc[1].item()), 0.0))
            radius = max(opts.bound_ratio * max(norm_p, 1.0), 1.0e-12)
            bound_scale = radial_scale_scalar((opts.lr * norm_u) / radius, opts.is_triangle)
            sc[4] = bound_scale

    radial_tensor = torch.tensor(bound_scale, device=p.device, dtype=torch.float32) if opts.bound_mode == 1 else None
    mask_sum_post = u_sq_sum_post = p_sq_sum_post = 0.0
    norm_p_pre_f64: Optional[float] = None

    for offset in range(0, n_elem, chunk_size):
        end = min(offset + chunk_size, n_elem)
        p_c, g_c, m_c, ref_c = flat_p[offset:end], flat_g[offset:end], flat_m[offset:end], flat_ref[offset:end]
        v_c = flat_v[offset:end] if flat_v is not None else None
        elem_offset = shard_offset + offset

        u_eff, mask_m, m_new, v_new = _compute_momentum_only_chunk(
            g_c, m_c, v_c, opts, step, c1, c2, use_rtv, inv_sqrt_bc2_prev, cautious_scale,
        )
        _encode_state_from_f32(m_c, m_new, use_sr=opts.use_sr, seed=seed_m, offset_base=elem_offset, step_offset=weyl_m)
        if v_c is not None and v_new is not None:
            _encode_state_from_f32(v_c, v_new, use_sr=opts.use_sr, seed=seed_v, offset_base=elem_offset, step_offset=weyl_v)

        if use_single_pass:
            mask_sum_post += float(mask_m.sum().item())
            if opts.bound_mode == 1:
                u_sq_sum_post += float(torch.sum(u_eff * u_eff).item())
                p_sq_sum_post += float(torch.sum(ref_c.float() ** 2).item())
                if math.isinf(p_sq_sum_post) and norm_p_pre_f64 is None and not opts.fsdp_sync:
                    norm_p_pre_f64 = float(torch.linalg.vector_norm(flat_ref.double()).item())

        if opts.lr == 0.0:
            step_val = torch.zeros_like(u_eff)
        else:
            step_val = _apply_bound_scalar(
                u_eff.mul(opts.lr), ref_c.float(), opts.bound, opts.bound_type, opts.bound_ratio, p.dtype,
                radial_scale=radial_tensor, is_triangle=opts.is_triangle, bound_floor=opts.bound_floor,
            )
            step_val = torch.nan_to_num(step_val, nan=0.0, posinf=0.0, neginf=0.0)

        if has_master:
            _apply_master_update(ref_c, p_c, step_val, opts.lr, opts.weight_decay, opts.cautious_weight_decay)
        else:
            _sr_apply_step_val(
                p_c, step_val, opts.lr, opts.weight_decay, opts.use_sr,
                seed=seed_p, offset_base=elem_offset, step_offset=weyl_p,
                cautious_weight_decay=opts.cautious_weight_decay,
            )

    if use_single_pass:
        sc[:3].zero_()
        sc[0] = mask_sum_post
        if opts.bound_mode == 1:
            sc[1] = u_sq_sum_post
            sc[2] = p_sq_sum_post
        total_el = sync_fsdp_scratch(sc, n_elem, process_groups=process_groups) if opts.fsdp_sync else float(n_elem)
        m_bar = max(min(float(sc[0].item()) / max(total_el, 1.0), 1.0), opts.clamp_min)
        target_c = 1.0 / m_bar
        sc[3] = opts.ema_decay * float(sc[3].item()) + (1.0 - opts.ema_decay) * target_c
        if opts.bound_mode == 1:
            norm_p = norm_p_pre_f64 if norm_p_pre_f64 is not None else _compute_norm_p(float(sc[2].item()), flat_ref, opts.fsdp_sync)
            norm_u = math.sqrt(max(float(sc[1].item()), 0.0))
            radius = max(opts.bound_ratio * max(norm_p, 1.0), 1.0e-12)
            target_b = radial_scale_scalar((opts.lr * norm_u) / radius, opts.is_triangle)
            old_b = float(sc[4].item())
            gamma_eff = min(opts.ema_decay, 0.10) if target_b < old_b else opts.ema_decay
            sc[4] = gamma_eff * old_b + (1.0 - gamma_eff) * target_b
    sc[:3].zero_()
    sc[5].zero_()

    if not p.is_contiguous():
        p.copy_(p_work)
    if not exp_avg.is_contiguous():
        exp_avg.copy_(m_work)
    if v_work is not None and exp_avg_sq is not None and not exp_avg_sq.is_contiguous():
        exp_avg_sq.copy_(v_work)
    if has_master and not ref_p.is_contiguous():
        ref_p.copy_(ref_work)


def _resolve_triton_mode(opts: StepOptions, loc_p: List[Tensor]) -> bool:
    deterministic = (
        torch.are_deterministic_algorithms_enabled()
        if hasattr(torch, "are_deterministic_algorithms_enabled")
        else False
    )
    all_cuda = bool(loc_p) and all(p.is_cuda for p in loc_p) and torch.cuda.is_available()
    if opts.execution == "triton":
        if deterministic:
            logger.warning(
                "LuminaVCautiousExperimental: deterministic algorithms enabled; "
                "routing execution='triton' to 'eager' to avoid non-deterministic atomic reductions."
            )
            return False
        if not HAS_TRITON:
            raise RuntimeError(backend_unavailable_message("triton", reason="Triton package is not installed"))
        if not all_cuda:
            raise RuntimeError(
                backend_unavailable_message("triton", reason="Triton momentum-only kernel requires CUDA tensors")
            )
        probe_ok, probe_msg = probe_triton_runtime(loc_p[0].device)
        if not probe_ok:
            raise RuntimeError(backend_unavailable_message("triton", reason=probe_msg))
        return True
    if opts.execution == "auto" and HAS_TRITON and all_cuda and not deterministic:
        probe_ok, _ = probe_triton_runtime(loc_p[0].device)
        return probe_ok
    return False


def step_momentum_only_batch(
    group: Dict[str, Any],
    params: List[Tensor],
    grads: List[Optional[Tensor]],
    exp_avgs: List[Tensor],
    exp_avg_sqs: List[Optional[Tensor]],
    master_params: List[Optional[Tensor]],
    scratches: List[Tensor],
    steps: List[int],
    orig_indices: List[int],
    *,
    fallback_seed: int = 1337,
    allow_collectives: bool = True,
) -> str:
    opts = StepOptions.from_group(group, fallback_seed=fallback_seed)
    mp_list: Optional[List[Tensor]] = (
        [p if mp is None else mp for p, mp in zip(params, master_params)]
        if any(mp is not None for mp in master_params)
        else None
    )
    loc_p, loc_g, loc_m, loc_v, loc_mp, shard_groups, shard_offsets = prepare_fsdp_local_views(
        params, grads, exp_avgs, exp_avg_sqs, mp_list,
        fsdp_sync=opts.fsdp_sync, use_sr=opts.use_sr, allow_collectives=allow_collectives,
    )
    if not allow_collectives and opts.fsdp_sync:
        opts = replace(opts, fsdp_sync=False)

    use_triton = _resolve_triton_mode(opts, loc_p)
    used_triton = False
    for i, p in enumerate(loc_p):
        g_i = loc_g[i]
        sc_i = scratches[i]
        st_i = int(steps[i])
        if p.numel() == 0 or g_i is None:
            if opts.fsdp_sync:
                _sync_empty_fsdp_momentum_only_shard(sc_i, st_i, opts, process_groups=shard_groups[i])
            continue
        ref_p = loc_mp[i] if (loc_mp is not None and loc_mp[i] is not p) else p
        v_i = loc_v[i] if opts.is_dual else None
        if use_triton:
            try:
                step_momentum_only_triton_param(
                    p, g_i, loc_m[i], v_i, ref_p, sc_i, opts, st_i,
                    param_idx=orig_indices[i], process_groups=shard_groups[i], shard_offset=shard_offsets[i],
                )
                used_triton = True
                continue
            except Exception as exc:
                if opts.execution == "triton":
                    raise
                logger.warning("LuminaVCautiousExperimental: Triton step failed (%s); falling back to eager.", exc)
                sc_i[:3].zero_()
                sc_i[5].zero_()
                use_triton = False
        step_momentum_only_param(
            p, g_i, loc_m[i], v_i, ref_p, sc_i, opts, st_i,
            param_idx=orig_indices[i], process_groups=shard_groups[i], shard_offset=shard_offsets[i],
        )
    return "triton_momentum_only" if used_triton else "eager_momentum_only"
