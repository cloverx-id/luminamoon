from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._base import HAS_TRITON, _HAS_TORCH, tl, torch, triton

if TYPE_CHECKING:
    _bn2d_finalize_stat_kernel: Any = None
    _bn2d_finalize_bwd_kernel: Any = None
    _ra_bn2d_nchw_fused_fwd_kernel: Any = None
    _ra_bn2d_nchw_fused_bwd_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _bn2d_finalize_stat_kernel(
        p_ptr,
        stat_out_ptr,
        inv_d_out_ptr,
        C,
        n_splits,
        inv_m,
        eps,
        COMPUTE_INV_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        c = tl.program_id(0)
        if c < C:
            s_offs = tl.arange(0, BLOCK_S)
            acc = 0.0
            base = c.to(tl.int64) * n_splits
            for s0 in range(0, n_splits, BLOCK_S):
                idx = s0 + s_offs
                acc += tl.sum(tl.load(p_ptr + base + idx, mask=idx < n_splits, other=0.0), axis=0)
            val = acc * inv_m
            tl.store(stat_out_ptr + c, val)
            if COMPUTE_INV_D:
                tl.store(inv_d_out_ptr + c, 1.0 / (val + eps))

    @triton.jit
    def _bn2d_finalize_bwd_kernel(
        p_gy_ptr,
        p_gy_xh_ptr,
        p_sgn_ptr,
        w_ptr,
        dw_ptr,
        db_ptr,
        u_bar_ptr,
        c1_ptr,
        s_bar_ptr,
        C,
        n_splits,
        inv_m,
        HAS_WEIGHT: tl.constexpr,
        TRAINING: tl.constexpr,
        NEED_DW: tl.constexpr,
        NEED_DB: tl.constexpr,
        DW_IS_FP16: tl.constexpr,
        DB_IS_FP16: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        c = tl.program_id(0)
        if c < C:
            s_offs = tl.arange(0, BLOCK_S)
            s_gy = 0.0
            s_gy_xh = 0.0
            s_sgn = 0.0
            base = c.to(tl.int64) * n_splits
            for s0 in range(0, n_splits, BLOCK_S):
                idx = s0 + s_offs
                m = idx < n_splits
                s_gy += tl.sum(tl.load(p_gy_ptr + base + idx, mask=m, other=0.0), axis=0)
                s_gy_xh += tl.sum(tl.load(p_gy_xh_ptr + base + idx, mask=m, other=0.0), axis=0)
                if TRAINING:
                    s_sgn += tl.sum(tl.load(p_sgn_ptr + base + idx, mask=m, other=0.0), axis=0)
            if NEED_DW:
                v = (
                    tl.where(s_gy_xh == s_gy_xh, tl.maximum(tl.minimum(s_gy_xh, 65504.0), -65504.0), s_gy_xh)
                    if DW_IS_FP16
                    else s_gy_xh
                )
                tl.store(dw_ptr + c, v)
            if NEED_DB:
                v = (
                    tl.where(s_gy == s_gy, tl.maximum(tl.minimum(s_gy, 65504.0), -65504.0), s_gy)
                    if DB_IS_FP16
                    else s_gy
                )
                tl.store(db_ptr + c, v)
            if TRAINING:
                w_c = tl.load(w_ptr + c).to(tl.float32) if HAS_WEIGHT else 1.0
                tl.store(u_bar_ptr + c, (s_gy * w_c) * inv_m)
                tl.store(c1_ptr + c, (s_gy_xh * w_c) * inv_m)
                tl.store(s_bar_ptr + c, s_sgn * inv_m)
            else:
                tl.store(u_bar_ptr + c, 0.0)
                tl.store(c1_ptr + c, 0.0)
                tl.store(s_bar_ptr + c, 0.0)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 512}, num_warps=4),
            triton.Config({"BLOCK_M": 1024}, num_warps=4),
            triton.Config({"BLOCK_M": 1024}, num_warps=8),
            triton.Config({"BLOCK_M": 2048}, num_warps=8),
        ],
        key=["S", "M"],
    )
    @triton.jit
    def _ra_bn2d_nchw_fused_fwd_kernel(
        x_ptr,
        y_ptr,
        mean_ptr,
        mad_ptr,
        inv_d_ptr,
        w_ptr,
        b_ptr,
        stride_b,
        S,
        M,
        eps,
        HAS_AFFINE: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        c_off = c * S
        offs_base = tl.arange(0, BLOCK_M)

        acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        pos = 0
        while pos < M:
            idx = pos + offs_base
            mask = idx < M
            b = idx // S
            s = idx - b * S
            x = tl.load(x_ptr + b.to(tl.int64) * stride_b + c_off + s.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
            acc += x
            pos += BLOCK_M
        mean_c = tl.sum(acc, axis=0) / M

        acc_mad = tl.zeros([BLOCK_M], dtype=tl.float32)
        pos = 0
        while pos < M:
            idx = pos + offs_base
            mask = idx < M
            b = idx // S
            s = idx - b * S
            x = tl.load(x_ptr + b.to(tl.int64) * stride_b + c_off + s.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
            acc_mad += tl.where(mask, tl.abs(x - mean_c), 0.0)
            pos += BLOCK_M
        mad_c = tl.sum(acc_mad, axis=0) / M
        inv_d_c = 1.0 / (mad_c + eps)

        tl.store(mean_ptr + c, mean_c)
        tl.store(mad_ptr + c, mad_c)
        tl.store(inv_d_ptr + c, inv_d_c)

        if HAS_AFFINE:
            w_c = tl.load(w_ptr + c).to(tl.float32)
            b_c = tl.load(b_ptr + c).to(tl.float32)
            scale_c = inv_d_c * w_c
        else:
            scale_c = inv_d_c
            b_c = 0.0

        pos = 0
        while pos < M:
            idx = pos + offs_base
            mask = idx < M
            b = idx // S
            s = idx - b * S
            ptr_off = b.to(tl.int64) * stride_b + c_off + s.to(tl.int64)
            x = tl.load(x_ptr + ptr_off, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean_c) * scale_c + b_c
            if IS_FP16:
                y = tl.where(y == y, tl.maximum(tl.minimum(y, 65504.0), -65504.0), y)
            tl.store(y_ptr + ptr_off, y, mask=mask)
            pos += BLOCK_M

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 512}, num_warps=4),
            triton.Config({"BLOCK_M": 1024}, num_warps=4),
            triton.Config({"BLOCK_M": 1024}, num_warps=8),
            triton.Config({"BLOCK_M": 2048}, num_warps=8),
        ],
        key=["S", "M"],
    )
    @triton.jit
    def _ra_bn2d_nchw_fused_bwd_kernel(
        gy_ptr,
        x_ptr,
        dx_ptr,
        mean_ptr,
        inv_d_ptr,
        w_ptr,
        dw_ptr,
        db_ptr,
        stride_b,
        S,
        M,
        HAS_WEIGHT: tl.constexpr,
        TRAINING: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DW: tl.constexpr,
        NEED_DB: tl.constexpr,
        IS_FP16: tl.constexpr,
        DW_IS_FP16: tl.constexpr,
        DB_IS_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        c_off = c * S
        offs_base = tl.arange(0, BLOCK_M)
        mean_c = tl.load(mean_ptr + c).to(tl.float32)
        inv_d_c = tl.load(inv_d_ptr + c).to(tl.float32)
        w_c = tl.load(w_ptr + c).to(tl.float32) if HAS_WEIGHT else 1.0

        acc_gy = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_gy_xh = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_sgn = tl.zeros([BLOCK_M], dtype=tl.float32)
        pos = 0
        while pos < M:
            idx = pos + offs_base
            mask = idx < M
            b = idx // S
            s = idx - b * S
            ptr_off = b.to(tl.int64) * stride_b + c_off + s.to(tl.int64)
            gy = tl.load(gy_ptr + ptr_off, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + ptr_off, mask=mask, other=0.0).to(tl.float32)
            d = x - mean_c
            acc_gy += gy
            acc_gy_xh += gy * (d * inv_d_c)
            if TRAINING:
                sgn = tl.where(mask, (d > 0.0).to(tl.float32) - (d < 0.0).to(tl.float32), 0.0)
                acc_sgn += sgn
            pos += BLOCK_M

        sum_gy = tl.sum(acc_gy, axis=0)
        sum_gy_xh = tl.sum(acc_gy_xh, axis=0)
        sum_sgn = tl.sum(acc_sgn, axis=0)

        if NEED_DW:
            v = (
                tl.where(sum_gy_xh == sum_gy_xh, tl.maximum(tl.minimum(sum_gy_xh, 65504.0), -65504.0), sum_gy_xh)
                if DW_IS_FP16
                else sum_gy_xh
            )
            tl.store(dw_ptr + c, v)
        if NEED_DB:
            v = (
                tl.where(sum_gy == sum_gy, tl.maximum(tl.minimum(sum_gy, 65504.0), -65504.0), sum_gy)
                if DB_IS_FP16
                else sum_gy
            )
            tl.store(db_ptr + c, v)

        if NEED_DX:
            if TRAINING:
                inv_m = 1.0 / M
                u_bar_c = (sum_gy * w_c) * inv_m
                c1_c = (sum_gy_xh * w_c) * inv_m
                s_bar_c = sum_sgn * inv_m
            else:
                u_bar_c = 0.0
                c1_c = 0.0
                s_bar_c = 0.0

            pos = 0
            while pos < M:
                idx = pos + offs_base
                mask = idx < M
                b = idx // S
                s = idx - b * S
                ptr_off = b.to(tl.int64) * stride_b + c_off + s.to(tl.int64)
                gy = tl.load(gy_ptr + ptr_off, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + ptr_off, mask=mask, other=0.0).to(tl.float32)
                u = gy * w_c
                d = x - mean_c
                sgn = (d > 0.0).to(tl.float32) - (d < 0.0).to(tl.float32)
                dx = inv_d_c * ((u - u_bar_c) - c1_c * (sgn - s_bar_c))
                if IS_FP16:
                    dx = tl.where(dx == dx, tl.maximum(tl.minimum(dx, 65504.0), -65504.0), dx)
                tl.store(dx_ptr + ptr_off, dx, mask=mask)
                pos += BLOCK_M
else:
    _bn2d_finalize_stat_kernel = None
    _bn2d_finalize_bwd_kernel = None
    _ra_bn2d_nchw_fused_fwd_kernel = None
    _ra_bn2d_nchw_fused_bwd_kernel = None


_SM_CACHE: dict[int, int] = {}


def _bn2d_sm_count(device: Any) -> int:
    if not (_HAS_TORCH and torch is not None and hasattr(torch, "cuda")):
        return 64
    idx = getattr(device, "index", None)
    if idx is None:
        return 64
    cached = _SM_CACHE.get(int(idx))
    if cached is not None:
        return cached
    try:
        sm = max(16, int(torch.cuda.get_device_properties(int(idx)).multi_processor_count))
    except Exception:
        sm = 64
    _SM_CACHE[int(idx)] = sm
    return sm


def _use_nchw_l2_fused(C: int, M: int, elem_size: int, device: Any) -> bool:
    # Single-kernel L2-resident path when C saturates all SMs and per-channel slice fits in L2.
    return bool(C >= _bn2d_sm_count(device) and (M * elem_size) <= 512 * 1024)
