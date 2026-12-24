from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Optional, Tuple

from ._base import (
    HAS_TRITON, _HAS_TORCH, _dev_idx, _int_spec, _launch_ck_direct,
    _ptr_aligned, _store_ck, tl, torch, triton,
)
from ._vision_bn_fused import _bn2d_finalize_bwd_kernel, _bn2d_finalize_stat_kernel, _bn2d_sm_count

_NHWC_CK_CACHE: OrderedDict[Tuple[Any, ...], Any] = OrderedDict()

if TYPE_CHECKING:
    _ra_bn2d_nhwc_sum_x_kernel: Any = None
    _ra_bn2d_nhwc_sum_mad_kernel: Any = None
    _ra_bn2d_nhwc_norm_fwd_kernel: Any = None
    _ra_bn2d_nhwc_bwd_reduce_kernel: Any = None
    _ra_bn2d_nhwc_bwd_dx_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _ra_bn2d_nhwc_sum_x_kernel(
        x_ptr,
        out_ptr,
        M,
        C,
        n_splits,
        chunk_m,
        inv_m,
        SINGLE_SPLIT: tl.constexpr,
        EVEN_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        c_tile = tl.program_id(0)
        sp = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        start = sp * chunk_m
        end = tl.minimum(start + chunk_m, M)

        acc_2d = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
        m_base = tl.arange(0, BLOCK_M)
        pos = start
        while pos < end:
            m_offs = pos + m_base
            mask = (m_offs[:, None] < end) if EVEN_C else ((m_offs[:, None] < end) & c_mask[None, :])
            ptrs = m_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)
            acc_2d += tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            pos += BLOCK_M
        acc = tl.sum(acc_2d, axis=0)

        if SINGLE_SPLIT:
            tl.store(out_ptr + c_offs, acc * inv_m, mask=c_mask)
        else:
            tl.store(out_ptr + c_offs.to(tl.int64) * n_splits + sp, acc, mask=c_mask)

    @triton.jit
    def _ra_bn2d_nhwc_sum_mad_kernel(
        x_ptr,
        mean_ptr,
        mad_out_ptr,
        inv_d_out_ptr,
        M,
        C,
        n_splits,
        chunk_m,
        inv_m,
        eps,
        SINGLE_SPLIT: tl.constexpr,
        EVEN_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        c_tile = tl.program_id(0)
        sp = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mean_c = tl.load(mean_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        start = sp * chunk_m
        end = tl.minimum(start + chunk_m, M)

        acc_2d = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
        m_base = tl.arange(0, BLOCK_M)
        pos = start
        while pos < end:
            m_offs = pos + m_base
            mask = (m_offs[:, None] < end) if EVEN_C else ((m_offs[:, None] < end) & c_mask[None, :])
            ptrs = m_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            acc_2d += tl.where(mask, tl.abs(x - mean_c[None, :]), 0.0)
            pos += BLOCK_M
        acc = tl.sum(acc_2d, axis=0)

        if SINGLE_SPLIT:
            mad_c = acc * inv_m
            tl.store(mad_out_ptr + c_offs, mad_c, mask=c_mask)
            tl.store(inv_d_out_ptr + c_offs, 1.0 / (mad_c + eps), mask=c_mask)
        else:
            tl.store(mad_out_ptr + c_offs.to(tl.int64) * n_splits + sp, acc, mask=c_mask)

    @triton.jit
    def _ra_bn2d_nhwc_norm_fwd_kernel(
        x_ptr,
        y_ptr,
        mean_ptr,
        inv_d_ptr,
        weight_ptr,
        bias_ptr,
        M,
        C,
        HAS_AFFINE: tl.constexpr,
        EVEN_C: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        m_tile = tl.program_id(0)
        c_tile = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        c_mask = c_offs < C
        mask = (m_offs[:, None] < M) if EVEN_C else ((m_offs[:, None] < M) & c_mask[None, :])
        ptrs = m_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)

        mean_c = tl.load(mean_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        inv_d_c = tl.load(inv_d_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
        x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        if HAS_AFFINE:
            w_c = tl.load(weight_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
            b_c = tl.load(bias_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            y = (x - mean_c[None, :]) * (inv_d_c * w_c)[None, :] + b_c[None, :]
        else:
            y = (x - mean_c[None, :]) * inv_d_c[None, :]
        if IS_FP16:
            y = tl.where(y == y, tl.maximum(tl.minimum(y, 65504.0), -65504.0), y)
        tl.store(y_ptr + ptrs, y, mask=mask)

    @triton.jit
    def _ra_bn2d_nhwc_bwd_reduce_kernel(
        grad_y_ptr,
        x_ptr,
        mean_ptr,
        inv_d_ptr,
        p_gy_ptr,
        p_gy_xhat_ptr,
        p_sgn_ptr,
        M,
        C,
        n_splits,
        chunk_m,
        EVEN_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        c_tile = tl.program_id(0)
        sp = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mean_c = tl.load(mean_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        inv_d_c = tl.load(inv_d_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
        start = sp * chunk_m
        end = tl.minimum(start + chunk_m, M)

        acc_gy_2d = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
        acc_gy_xh_2d = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
        acc_sgn_2d = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
        m_base = tl.arange(0, BLOCK_M)
        pos = start
        while pos < end:
            m_offs = pos + m_base
            mask = (m_offs[:, None] < end) if EVEN_C else ((m_offs[:, None] < end) & c_mask[None, :])
            ptrs = m_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)
            gy = tl.load(grad_y_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            d = x - mean_c[None, :]
            sgn = tl.where(mask, (d > 0.0).to(tl.float32) - (d < 0.0).to(tl.float32), 0.0)
            acc_gy_2d += gy
            acc_gy_xh_2d += gy * (d * inv_d_c[None, :])
            acc_sgn_2d += sgn
            pos += BLOCK_M

        out_offs = c_offs.to(tl.int64) * n_splits + sp
        tl.store(p_gy_ptr + out_offs, tl.sum(acc_gy_2d, axis=0), mask=c_mask)
        tl.store(p_gy_xhat_ptr + out_offs, tl.sum(acc_gy_xh_2d, axis=0), mask=c_mask)
        tl.store(p_sgn_ptr + out_offs, tl.sum(acc_sgn_2d, axis=0), mask=c_mask)

    @triton.jit
    def _ra_bn2d_nhwc_bwd_dx_kernel(
        grad_y_ptr,
        x_ptr,
        dx_ptr,
        mean_ptr,
        inv_d_ptr,
        weight_ptr,
        u_bar_ptr,
        c1_ptr,
        s_bar_ptr,
        M,
        C,
        HAS_WEIGHT: tl.constexpr,
        EVEN_C: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        m_tile = tl.program_id(0)
        c_tile = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        c_mask = c_offs < C
        mask = (m_offs[:, None] < M) if EVEN_C else ((m_offs[:, None] < M) & c_mask[None, :])
        ptrs = m_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)

        mean_c = tl.load(mean_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        inv_d_c = tl.load(inv_d_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
        u_bar_c = tl.load(u_bar_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        c1_c = tl.load(c1_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        s_bar_c = tl.load(s_bar_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        gy = tl.load(grad_y_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            w_c = tl.load(weight_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
            u = gy * w_c[None, :]
        else:
            u = gy
        d = x - mean_c[None, :]
        sgn = (d > 0.0).to(tl.float32) - (d < 0.0).to(tl.float32)
        dx = inv_d_c[None, :] * ((u - u_bar_c[None, :]) - c1_c[None, :] * (sgn - s_bar_c[None, :]))
        if IS_FP16:
            dx = tl.where(dx == dx, tl.maximum(tl.minimum(dx, 65504.0), -65504.0), dx)
        tl.store(dx_ptr + ptrs, dx, mask=mask)
else:
    _ra_bn2d_nhwc_sum_x_kernel = None
    _ra_bn2d_nhwc_sum_mad_kernel = None
    _ra_bn2d_nhwc_norm_fwd_kernel = None
    _ra_bn2d_nhwc_bwd_reduce_kernel = None
    _ra_bn2d_nhwc_bwd_dx_kernel = None


def _is_channels_last_4d(x: Any) -> bool:
    if not (_HAS_TORCH and isinstance(x, torch.Tensor) and x.ndim == 4):
        return False
    return bool(x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous())


def _nhwc_tile_plan(C: int, M: int, device: Any = None) -> Tuple[int, int, int, int, int, int]:
    # Register-light reduction tile (block_m_red=8) prevents 2D accumulator spilling in bwd_reduce.
    if C >= 64:
        block_c, block_m_red, block_m_ew, num_warps = 64, 8, 8, 4
    elif C >= 32:
        block_c, block_m_red, block_m_ew, num_warps = 32, 16, 32, 4
    else:
        block_c, block_m_red, block_m_ew, num_warps = 16, 32, 64, 4
    c_tiles = (C + block_c - 1) // block_c
    max_by_m = max(1, (M + 1023) // 1024)
    target_ctas = max(160, _bn2d_sm_count(device) * 4)
    target_by_c = max(1, (target_ctas + c_tiles - 1) // c_tiles)
    n_splits = min(64, max_by_m, target_by_c)
    chunk_m = (M + n_splits - 1) // n_splits
    return block_c, block_m_red, block_m_ew, num_warps, n_splits, chunk_m


def _launch_cached(key: Tuple[Any, ...], device: Any, grid: Tuple[int, int, int], args: Tuple[Any, ...], launch_fn: Any) -> None:
    if not _launch_ck_direct(_NHWC_CK_CACHE, key, device, grid, args):
        with torch.cuda.device(device):
            ck = launch_fn()
        if hasattr(ck, "__getitem__"):
            _store_ck(_NHWC_CK_CACHE, key, ck)


def triton_ra_batch_norm2d_nhwc(
    x: Any,
    weight: Optional[Any],
    bias: Optional[Any],
    running_mean: Optional[Any],
    running_mad: Optional[Any],
    *,
    training: bool,
    eps: float = 1e-5,
) -> Optional[Tuple[Any, Any, Any, Any]]:
    """Coalesced NHWC (channels_last) Triton RaBatchNorm2d forward without NCHW layout conversion."""
    if not (HAS_TRITON and _HAS_TORCH and isinstance(x, torch.Tensor) and x.is_cuda):
        return None
    B, C, H, W = x.shape
    M = B * H * W
    if C == 0 or M == 0:
        return None

    x_2d = x.permute(0, 2, 3, 1).reshape(M, C)
    has_affine = weight is not None and bias is not None
    w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_affine else x_2d
    b_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_affine else x_2d
    block_c, block_m_red, block_m_ew, num_warps, n_splits, chunk_m = _nhwc_tile_plan(C, M, x.device)
    c_tiles = triton.cdiv(C, block_c)
    even_c = (C % block_c) == 0
    inv_m = 1.0 / float(M)
    dev_idx = _dev_idx(x.device)
    dt = x.dtype

    if training:
        mean_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
        mad_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
        inv_d_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
        if n_splits == 1:
            a1 = (x_2d, mean_f32, M, C, 1, chunk_m, inv_m)
            k1 = ("nx1", dev_idx, dt, even_c, block_m_red, block_c, num_warps, _int_spec(M), _int_spec(C), _ptr_aligned(x_2d, mean_f32))
            _launch_cached(k1, x.device, (c_tiles, 1, 1), a1, lambda: _ra_bn2d_nhwc_sum_x_kernel[(c_tiles, 1)](
                *a1, SINGLE_SPLIT=True, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            ))
            a2 = (x_2d, mean_f32, mad_f32, inv_d_f32, M, C, 1, chunk_m, inv_m, float(eps))
            k2 = ("nm1", dev_idx, dt, even_c, block_m_red, block_c, num_warps, _int_spec(M), _int_spec(C), _ptr_aligned(x_2d, mean_f32, mad_f32, inv_d_f32))
            _launch_cached(k2, x.device, (c_tiles, 1, 1), a2, lambda: _ra_bn2d_nhwc_sum_mad_kernel[(c_tiles, 1)](
                *a2, SINGLE_SPLIT=True, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            ))
        else:
            p_buf = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
            a1 = (x_2d, p_buf, M, C, n_splits, chunk_m, inv_m)
            k1 = ("nxs", dev_idx, dt, even_c, block_m_red, block_c, num_warps, _int_spec(M), _int_spec(C), _int_spec(n_splits), _int_spec(chunk_m), _ptr_aligned(x_2d, p_buf))
            _launch_cached(k1, x.device, (c_tiles, n_splits, 1), a1, lambda: _ra_bn2d_nhwc_sum_x_kernel[(c_tiles, n_splits)](
                *a1, SINGLE_SPLIT=False, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            ))
            af1 = (p_buf, mean_f32, inv_d_f32, C, n_splits, inv_m, float(eps))
            kf1 = ("nfs0", dev_idx, _int_spec(C), _int_spec(n_splits), _ptr_aligned(p_buf, mean_f32, inv_d_f32))
            _launch_cached(kf1, x.device, (C, 1, 1), af1, lambda: _bn2d_finalize_stat_kernel[(C,)](
                *af1, COMPUTE_INV_D=False, BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
            ))
            a2 = (x_2d, mean_f32, p_buf, p_buf, M, C, n_splits, chunk_m, inv_m, float(eps))
            k2 = ("nms", dev_idx, dt, even_c, block_m_red, block_c, num_warps, _int_spec(M), _int_spec(C), _int_spec(n_splits), _int_spec(chunk_m), _ptr_aligned(x_2d, mean_f32, p_buf))
            _launch_cached(k2, x.device, (c_tiles, n_splits, 1), a2, lambda: _ra_bn2d_nhwc_sum_mad_kernel[(c_tiles, n_splits)](
                *a2, SINGLE_SPLIT=False, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            ))
            af2 = (p_buf, mad_f32, inv_d_f32, C, n_splits, inv_m, float(eps))
            kf2 = ("nfs1", dev_idx, _int_spec(C), _int_spec(n_splits), _ptr_aligned(p_buf, mad_f32, inv_d_f32))
            _launch_cached(kf2, x.device, (C, 1, 1), af2, lambda: _bn2d_finalize_stat_kernel[(C,)](
                *af2, COMPUTE_INV_D=True, BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
            ))
    else:
        if running_mean is None or running_mad is None:
            return None
        mean_f32 = running_mean.to(torch.float32).contiguous()
        mad_f32 = running_mad.to(torch.float32).contiguous()
        inv_d_f32 = 1.0 / (mad_f32 + float(eps))

    y = torch.empty_like(x)
    y_2d = y.permute(0, 2, 3, 1).reshape(M, C)
    afwd = (x_2d, y_2d, mean_f32, inv_d_f32, w_c, b_c, M, C)
    kfwd = ("nnf", dev_idx, dt, w_c.dtype, b_c.dtype, has_affine, even_c, block_m_ew, block_c, num_warps, _int_spec(M), _int_spec(C), _ptr_aligned(x_2d, y_2d, mean_f32, inv_d_f32, w_c, b_c))
    m_tiles = triton.cdiv(M, block_m_ew)
    _launch_cached(kfwd, x.device, (m_tiles, c_tiles, 1), afwd, lambda: _ra_bn2d_nhwc_norm_fwd_kernel[(m_tiles, c_tiles)](
        *afwd, HAS_AFFINE=has_affine, EVEN_C=even_c, IS_FP16=(dt == torch.float16),
        BLOCK_M=block_m_ew, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
    ))
    return y, mean_f32, mad_f32, inv_d_f32


def triton_ra_batch_norm2d_nhwc_backward(
    grad_y: Any,
    x: Any,
    mean_f32: Any,
    inv_d_f32: Any,
    weight: Optional[Any],
    *,
    training: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    bias_dtype: Any = None,
) -> Optional[Tuple[Optional[Any], Optional[Any], Optional[Any]]]:
    """Coalesced NHWC (channels_last) Triton RaBatchNorm2d backward without NCHW layout conversion."""
    if not (HAS_TRITON and _HAS_TORCH and isinstance(x, torch.Tensor) and x.is_cuda):
        return None
    B, C, H, W = x.shape
    M = B * H * W
    if C == 0 or M == 0:
        return None

    gy_nhwc = grad_y if grad_y.is_contiguous(memory_format=torch.channels_last) else grad_y.contiguous(memory_format=torch.channels_last)
    gy_2d = gy_nhwc.permute(0, 2, 3, 1).reshape(M, C)
    x_2d = x.permute(0, 2, 3, 1).reshape(M, C)
    m_c = mean_f32 if mean_f32.is_contiguous() else mean_f32.contiguous()
    id_c = inv_d_f32 if inv_d_f32.is_contiguous() else inv_d_f32.contiguous()
    has_w = weight is not None
    w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else x_2d

    block_c, block_m_red, block_m_ew, num_warps, n_splits, chunk_m = _nhwc_tile_plan(C, M, x.device)
    c_tiles = triton.cdiv(C, block_c)
    even_c = (C % block_c) == 0
    dev_idx = _dev_idx(x.device)
    dt = x.dtype

    p_gy = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
    p_gy_xh = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
    p_sgn = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
    ar = (gy_2d, x_2d, m_c, id_c, p_gy, p_gy_xh, p_sgn, M, C, n_splits, chunk_m)
    kr = ("nbr", dev_idx, dt, gy_2d.dtype, even_c, block_m_red, block_c, num_warps, _int_spec(M), _int_spec(C), _int_spec(n_splits), _int_spec(chunk_m), _ptr_aligned(gy_2d, x_2d, m_c, id_c, p_gy, p_gy_xh, p_sgn))
    _launch_cached(kr, x.device, (c_tiles, n_splits, 1), ar, lambda: _ra_bn2d_nhwc_bwd_reduce_kernel[(c_tiles, n_splits)](
        *ar, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
    ))

    dw_needed = bool(need_dw and weight is not None)
    db_dt = bias_dtype if bias_dtype is not None else (weight.dtype if weight is not None else x.dtype)
    dw = torch.empty((C,), device=x.device, dtype=weight.dtype) if dw_needed else None
    db = torch.empty((C,), device=x.device, dtype=db_dt) if need_db else None
    u_bar = torch.empty((C,), device=x.device, dtype=torch.float32)
    c1 = torch.empty((C,), device=x.device, dtype=torch.float32)
    s_bar = torch.empty((C,), device=x.device, dtype=torch.float32)
    dw_in, db_in = (dw if dw is not None else u_bar), (db if db is not None else u_bar)
    af = (p_gy, p_gy_xh, p_sgn, w_c, dw_in, db_in, u_bar, c1, s_bar, C, n_splits, 1.0 / float(M))
    kf = ("nfb", dev_idx, w_c.dtype, dw_in.dtype, db_in.dtype, has_w, training, dw_needed, need_db, _int_spec(C), _int_spec(n_splits), _ptr_aligned(p_gy, p_gy_xh, p_sgn, w_c, dw_in, db_in, u_bar, c1, s_bar))
    _launch_cached(kf, x.device, (C, 1, 1), af, lambda: _bn2d_finalize_bwd_kernel[(C,)](
        *af, HAS_WEIGHT=has_w, TRAINING=training, NEED_DW=dw_needed, NEED_DB=need_db,
        DW_IS_FP16=(dw is not None and dw.dtype == torch.float16),
        DB_IS_FP16=(db is not None and db.dtype == torch.float16),
        BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
    ))

    dx: Optional[Any] = None
    if need_dx:
        dx = torch.empty_like(x)
        dx_2d = dx.permute(0, 2, 3, 1).reshape(M, C)
        adx = (gy_2d, x_2d, dx_2d, m_c, id_c, w_c, u_bar, c1, s_bar, M, C)
        kdx = ("nbx", dev_idx, dt, gy_2d.dtype, w_c.dtype, has_w, even_c, block_m_ew, block_c, num_warps, _int_spec(M), _int_spec(C), _ptr_aligned(gy_2d, x_2d, dx_2d, m_c, id_c, w_c, u_bar, c1, s_bar))
        m_tiles = triton.cdiv(M, block_m_ew)
        _launch_cached(kdx, x.device, (m_tiles, c_tiles, 1), adx, lambda: _ra_bn2d_nhwc_bwd_dx_kernel[(m_tiles, c_tiles)](
            *adx, HAS_WEIGHT=has_w, EVEN_C=even_c, IS_FP16=(dt == torch.float16),
            BLOCK_M=block_m_ew, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
        ))
    return dx, dw, db
