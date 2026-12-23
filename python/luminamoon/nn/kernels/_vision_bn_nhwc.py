from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

from ._base import HAS_TRITON, _HAS_TORCH, tl, torch, triton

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
            mask = (m_offs[:, None] < end) & c_mask[None, :]
            ptrs = m_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            acc_2d += x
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
            mask = (m_offs[:, None] < end) & c_mask[None, :]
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
        IS_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        c_tile = tl.program_id(0)
        m_tile = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        c_mask = c_offs < C
        mask = (m_offs[:, None] < M) & c_mask[None, :]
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
            mask = (m_offs[:, None] < end) & c_mask[None, :]
            ptrs = m_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)
            gy = tl.load(grad_y_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            d = x - mean_c[None, :]
            sgn = tl.where(mask, (d > 0.0).to(tl.float32) - (d < 0.0).to(tl.float32), 0.0)
            acc_gy_2d += gy
            acc_gy_xh_2d += gy * (d * inv_d_c[None, :])
            acc_sgn_2d += sgn
            pos += BLOCK_M
        acc_gy = tl.sum(acc_gy_2d, axis=0)
        acc_gy_xh = tl.sum(acc_gy_xh_2d, axis=0)
        acc_sgn = tl.sum(acc_sgn_2d, axis=0)

        out_offs = c_offs.to(tl.int64) * n_splits + sp
        tl.store(p_gy_ptr + out_offs, acc_gy, mask=c_mask)
        tl.store(p_gy_xhat_ptr + out_offs, acc_gy_xh, mask=c_mask)
        tl.store(p_sgn_ptr + out_offs, acc_sgn, mask=c_mask)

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
        IS_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        c_tile = tl.program_id(0)
        m_tile = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        c_mask = c_offs < C
        mask = (m_offs[:, None] < M) & c_mask[None, :]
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
    # Treat as NHWC only when channels_last and not also NCHW-contiguous (e.g. C==1 or H==W==1).
    return bool(x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous())


_SM_COUNT_CACHE: dict[int, int] = {}


def _device_sm_count(device: Any) -> int:
    if not (_HAS_TORCH and torch is not None and hasattr(torch, "cuda")):
        return 64
    idx = getattr(device, "index", None)
    if idx is None:
        return 64
    cached = _SM_COUNT_CACHE.get(int(idx))
    if cached is not None:
        return cached
    try:
        sm = int(torch.cuda.get_device_properties(int(idx)).multi_processor_count)
    except Exception:
        sm = 64
    sm = max(sm, 16)
    _SM_COUNT_CACHE[int(idx)] = sm
    return sm


def _nhwc_tile_plan(C: int, M: int, device: Any = None) -> Tuple[int, int, int, int, int]:
    if C >= 128:
        block_c, block_m, num_warps = 128, 16, 4
    elif C >= 64:
        block_c, block_m, num_warps = 64, 32, 4
    elif C >= 32:
        block_c, block_m, num_warps = 32, 32, 4
    else:
        block_c, block_m, num_warps = 16, 64, 4
    c_tiles = (C + block_c - 1) // block_c
    max_by_m = max(1, (M + 2047) // 2048)
    target_ctas = max(160, _device_sm_count(device) * 4)
    target_by_c = max(1, (target_ctas + c_tiles - 1) // c_tiles)
    n_splits = min(64, max_by_m, target_by_c)
    chunk_m = (M + n_splits - 1) // n_splits
    return block_c, block_m, num_warps, n_splits, chunk_m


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

    # Zero-copy contiguous (M, C) view of a channels_last (B, C, H, W) tensor.
    x_2d = x.permute(0, 2, 3, 1).reshape(M, C)
    has_affine = weight is not None and bias is not None
    w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_affine else x_2d
    b_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_affine else x_2d
    block_c, block_m, num_warps, n_splits, chunk_m = _nhwc_tile_plan(C, M, x.device)
    c_tiles = triton.cdiv(C, block_c)
    inv_m = 1.0 / float(M)

    if training:
        if n_splits == 1:
            mean_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            _ra_bn2d_nhwc_sum_x_kernel[(c_tiles, 1)](
                x_2d, mean_f32, M, C, 1, chunk_m, inv_m,
                SINGLE_SPLIT=True, BLOCK_M=block_m, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            )
            mad_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            inv_d_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            _ra_bn2d_nhwc_sum_mad_kernel[(c_tiles, 1)](
                x_2d, mean_f32, mad_f32, inv_d_f32, M, C, 1, chunk_m, inv_m, float(eps),
                SINGLE_SPLIT=True, BLOCK_M=block_m, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            )
        else:
            p_sum = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
            _ra_bn2d_nhwc_sum_x_kernel[(c_tiles, n_splits)](
                x_2d, p_sum, M, C, n_splits, chunk_m, inv_m,
                SINGLE_SPLIT=False, BLOCK_M=block_m, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            )
            mean_f32 = p_sum.sum(dim=1) * inv_m
            p_mad = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
            _ra_bn2d_nhwc_sum_mad_kernel[(c_tiles, n_splits)](
                x_2d, mean_f32, p_mad, p_mad, M, C, n_splits, chunk_m, inv_m, float(eps),
                SINGLE_SPLIT=False, BLOCK_M=block_m, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            )
            mad_f32 = p_mad.sum(dim=1) * inv_m
            inv_d_f32 = 1.0 / (mad_f32 + float(eps))
    else:
        if running_mean is None or running_mad is None:
            return None
        mean_f32 = running_mean.to(torch.float32).contiguous()
        mad_f32 = running_mad.to(torch.float32).contiguous()
        inv_d_f32 = 1.0 / (mad_f32 + float(eps))

    y = torch.empty_like(x)
    y_2d = y.permute(0, 2, 3, 1).reshape(M, C)
    _ra_bn2d_nhwc_norm_fwd_kernel[(c_tiles, triton.cdiv(M, block_m))](
        x_2d, y_2d, mean_f32, inv_d_f32, w_c, b_c, M, C,
        HAS_AFFINE=has_affine, IS_FP16=(x.dtype == torch.float16),
        BLOCK_M=block_m, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
    )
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

    block_c, block_m, num_warps, n_splits, chunk_m = _nhwc_tile_plan(C, M, x.device)
    c_tiles = triton.cdiv(C, block_c)
    p_gy = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
    p_gy_xh = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
    p_sgn = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
    _ra_bn2d_nhwc_bwd_reduce_kernel[(c_tiles, n_splits)](
        gy_2d, x_2d, m_c, id_c, p_gy, p_gy_xh, p_sgn, M, C, n_splits, chunk_m,
        BLOCK_M=block_m, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
    )
    sum_gy = p_gy.squeeze(1) if n_splits == 1 else p_gy.sum(dim=1)
    sum_gy_xh = p_gy_xh.squeeze(1) if n_splits == 1 else p_gy_xh.sum(dim=1)
    sum_sgn = p_sgn.squeeze(1) if n_splits == 1 else p_sgn.sum(dim=1)

    def _cast_fp16_safe(t: Any, dt: Any) -> Any:
        return t.clamp(-65504.0, 65504.0).to(dt) if dt == torch.float16 else t.to(dt)

    dw = _cast_fp16_safe(sum_gy_xh, weight.dtype) if (need_dw and weight is not None) else None
    db_dt = bias_dtype if bias_dtype is not None else (weight.dtype if weight is not None else x.dtype)
    db = _cast_fp16_safe(sum_gy, db_dt) if need_db else None

    dx: Optional[Any] = None
    if need_dx:
        if training:
            inv_m = 1.0 / float(M)
            w_f32 = w_c.to(torch.float32) if has_w else None
            u_bar = (sum_gy * w_f32 if w_f32 is not None else sum_gy) * inv_m
            c1 = (sum_gy_xh * w_f32 if w_f32 is not None else sum_gy_xh) * inv_m
            s_bar = sum_sgn * inv_m
        else:
            zeros = torch.zeros((C,), device=x.device, dtype=torch.float32)
            u_bar, c1, s_bar = zeros, zeros, zeros
        dx = torch.empty_like(x)
        dx_2d = dx.permute(0, 2, 3, 1).reshape(M, C)
        _ra_bn2d_nhwc_bwd_dx_kernel[(c_tiles, triton.cdiv(M, block_m))](
            gy_2d, x_2d, dx_2d, m_c, id_c, w_c, u_bar, c1, s_bar, M, C,
            HAS_WEIGHT=has_w, IS_FP16=(x.dtype == torch.float16),
            BLOCK_M=block_m, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
        )
    return dx, dw, db
