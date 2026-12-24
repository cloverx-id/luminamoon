"""Fused SM-agnostic Triton kernels for experimental.nn (ra_erf, FP4 2D, Hadamard KV, T-MAC 2-bit)."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from luminamoon.nn.kernels._base import (
    HAS_TRITON,
    _dev_idx,
    _int_spec,
    _launch_ck_direct,
    _ptr_aligned,
    _store_ck,
    tl,
    triton,
)

_EXP_Q_CK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

if TYPE_CHECKING:
    _ra_erf_fwd_kernel: Any = None
    _ra_erf_bwd_kernel: Any = None
    _fp4_2d_block_quant_kernel: Any = None
    _hadamard_kv_quant_h16_kernel: Any = None
    _hadamard_kv_dequant_h16_kernel: Any = None
    _tmac_2bit_gemv_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _ra_erf_fwd_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        az = tl.minimum(tl.abs(x), 256.0)
        p = 1.0 + az * (0.278393 + az * (0.230389 + az * (0.000972 + az * 0.078108)))
        inv_p2 = 1.0 / (p * p)
        mag = 1.0 - inv_p2 * inv_p2
        out = tl.where(x >= 0.0, mag, -mag)
        out = tl.where(x == x, out, x)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _ra_erf_bwd_kernel(g_ptr, x_ptr, dx_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        abs_x = tl.abs(x)
        az = tl.minimum(abs_x, 256.0)
        p = 1.0 + az * (0.278393 + az * (0.230389 + az * (0.000972 + az * 0.078108)))
        dp = 0.278393 + az * (0.460778 + az * (0.002916 + az * 0.312432))
        inv_p = 1.0 / p
        inv_p2 = inv_p * inv_p
        deriv = tl.where(abs_x < 256.0, 4.0 * dp * (inv_p2 * inv_p2 * inv_p), 0.0)
        dx = tl.where(x == x, g * deriv, x)
        tl.store(dx_ptr + offs, dx, mask=mask)

    @triton.jit
    def _fp4_2d_block_quant_kernel(
        w_ptr, out_ptr, rows, cols, stride_r, stride_c,
        BLOCK: tl.constexpr, TILES_C: tl.constexpr,
    ):
        tr = tl.program_id(0)
        tc_grp = tl.program_id(1)
        r_offs = tr * BLOCK + tl.arange(0, BLOCK)
        c_offs = tc_grp * (BLOCK * TILES_C) + tl.arange(0, BLOCK * TILES_C)
        mask = (r_offs[:, None] < rows) & (c_offs[None, :] < cols)
        offs = r_offs[:, None].to(tl.int64) * stride_r + c_offs[None, :].to(tl.int64) * stride_c
        tile_wide = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        t3 = tl.reshape(tile_wide, (BLOCK, TILES_C, BLOCK))
        abs_t3 = tl.abs(t3)
        fin_abs = tl.where((t3 == t3) & (abs_t3 < float("inf")), abs_t3, 0.0)
        max_abs = tl.max(tl.max(fin_abs, axis=0), axis=1)
        safe_max = tl.maximum(max_abs, tl.full((), 1e-38, tl.float32))
        exp_raw = tl.ceil(tl.log2(safe_max / tl.full((), 6.0, tl.float32)))
        exp_val = tl.minimum(
            tl.maximum(exp_raw, tl.full((), -126.0, tl.float32)),
            tl.full((), 127.0, tl.float32),
        )
        one_f32 = tl.full((), 1.0, tl.float32)
        scale = tl.where(max_abs > 0.0, tl.exp2(exp_val), one_f32)[None, :, None]
        inv_scale = tl.where(max_abs > 0.0, tl.exp2(-exp_val), one_f32)[None, :, None]

        scaled = t3 * inv_scale
        sgn = tl.where(scaled < 0.0, tl.full((), -1.0, tl.float32), one_f32)
        mag = tl.minimum(tl.abs(scaled), tl.full((), 6.0, tl.float32))
        q_mag = tl.where(
            mag < tl.full((), 0.25, tl.float32), tl.full((), 0.0, tl.float32),
            tl.where(
                mag < tl.full((), 0.75, tl.float32), tl.full((), 0.5, tl.float32),
                tl.where(
                    mag < tl.full((), 1.25, tl.float32), one_f32,
                    tl.where(
                        mag < tl.full((), 1.75, tl.float32), tl.full((), 1.5, tl.float32),
                        tl.where(
                            mag < tl.full((), 2.5, tl.float32), tl.full((), 2.0, tl.float32),
                            tl.where(
                                mag < tl.full((), 3.5, tl.float32), tl.full((), 3.0, tl.float32),
                                tl.where(mag < tl.full((), 5.0, tl.float32), tl.full((), 4.0, tl.float32), tl.full((), 6.0, tl.float32)),
                            ),
                        ),
                    ),
                ),
            ),
        )
        f32_max = tl.full((), 3.4028234663852886e38, tl.float32)
        q_finite = tl.maximum(tl.minimum(sgn * q_mag * scale, f32_max), -f32_max)
        q_out = tl.where(t3 == t3, q_finite, t3)
        out_wide = tl.reshape(q_out, (BLOCK, BLOCK * TILES_C))
        tl.store(out_ptr + offs, out_wide, mask=mask)

    @triton.jit
    def _hadamard_kv_quant_h16_kernel(
        x_ptr, q_ptr, s_ptr, n_blocks, BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < n_blocks
        idx = g_offs[:, None].to(tl.int64) * 16 + tl.arange(0, 16)[None, :]
        v = tl.load(x_ptr + idx, mask=g_mask[:, None], other=0.0).to(tl.float32)
        v = tl.where(v == v, v, 0.0)
        v = tl.clamp(v, -1e36, 1e36)
        # 4-stage orthonormal H_16 butterfly in registers (scale = 0.25).
        v = tl.reshape(v, (BLOCK_GROUPS, 8, 2))
        a, b = tl.split(v)
        v = tl.reshape(tl.join(a + b, a - b), (BLOCK_GROUPS, 4, 2, 2))
        a, b = tl.split(tl.permute(v, (0, 1, 3, 2)))
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BLOCK_GROUPS, 2, 2, 4))
        a, b = tl.split(tl.permute(v, (0, 1, 3, 2)))
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BLOCK_GROUPS, 2, 8))
        a, b = tl.split(tl.permute(v, (0, 2, 1)))
        rot = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_GROUPS, 16)) * 0.25
        rot = tl.where(rot == rot, rot, 0.0)
        rot = tl.clamp(rot, -1e36, 1e36)
        absmax = tl.max(tl.abs(rot), axis=1)
        scale = tl.where(absmax > 0.0, absmax / 127.0, 1.0)
        # Round-to-nearest-even matching torch.round
        q_f = tl.clamp(tl.extra.cuda.libdevice.rint(rot / scale[:, None]), -127.0, 127.0)
        tl.store(q_ptr + idx, q_f.to(tl.int8), mask=g_mask[:, None])
        tl.store(s_ptr + g_offs, scale, mask=g_mask)

    @triton.jit
    def _hadamard_kv_dequant_h16_kernel(
        q_ptr, s_ptr, out_ptr, n_blocks, INVERT: tl.constexpr, BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < n_blocks
        idx = g_offs[:, None].to(tl.int64) * 16 + tl.arange(0, 16)[None, :]
        q = tl.load(q_ptr + idx, mask=g_mask[:, None], other=0).to(tl.float32)
        scale = tl.load(s_ptr + g_offs, mask=g_mask, other=1.0).to(tl.float32)
        rot = q * scale[:, None]
        if INVERT:
            v = tl.reshape(rot, (BLOCK_GROUPS, 8, 2))
            a, b = tl.split(v)
            v = tl.reshape(tl.join(a + b, a - b), (BLOCK_GROUPS, 4, 2, 2))
            a, b = tl.split(tl.permute(v, (0, 1, 3, 2)))
            v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BLOCK_GROUPS, 2, 2, 4))
            a, b = tl.split(tl.permute(v, (0, 1, 3, 2)))
            v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BLOCK_GROUPS, 2, 8))
            a, b = tl.split(tl.permute(v, (0, 2, 1)))
            rot = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_GROUPS, 16)) * 0.25
        tl.store(out_ptr + idx, rot, mask=g_mask[:, None])

    @triton.jit
    def _tmac_2bit_gemv_kernel(
        x_ptr, pw_ptr, scale_ptr, bias_ptr, y_ptr,
        B, Out, In, packed_cols,
        stride_xb, stride_pw_o, stride_yb,
        HAS_BIAS: tl.constexpr, BLOCK_O: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_o = tl.program_id(1)
        o_offs = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        o_mask = o_offs < Out

        acc = tl.zeros((BLOCK_O,), dtype=tl.float32)
        x_base = x_ptr + pid_b.to(tl.int64) * stride_xb
        BLOCK_K: tl.constexpr = BLOCK_P * 4

        for p0 in range(0, packed_cols, BLOCK_P):
            p_offs = p0 + tl.arange(0, BLOCK_P)
            p_mask = p_offs < packed_cols
            pw = tl.load(
                pw_ptr + o_offs[:, None].to(tl.int64) * stride_pw_o + p_offs[None, :],
                mask=o_mask[:, None] & p_mask[None, :],
                other=0,
            ).to(tl.int32)
            # Coalesced contiguous load and register de-interleave avoids 4x stride-4 loads.
            k_offs = p0 * 4 + tl.arange(0, BLOCK_K)
            x_vec = tl.load(x_base + k_offs, mask=k_offs < In, other=0.0).to(tl.float32)
            even, odd = tl.split(tl.reshape(x_vec, (BLOCK_P, 2, 2)))
            x0, x2 = tl.split(even)
            x1, x3 = tl.split(odd)

            # Codebook {-1.5, -0.5, +0.5, +1.5} equals (code - 1.5) for code in {0, 1, 2, 3}.
            w0 = (pw & 3).to(tl.float32) - 1.5
            w1 = ((pw >> 2) & 3).to(tl.float32) - 1.5
            w2 = ((pw >> 4) & 3).to(tl.float32) - 1.5
            w3 = ((pw >> 6) & 3).to(tl.float32) - 1.5
            acc += tl.sum(
                w0 * x0[None, :] + w1 * x1[None, :] + w2 * x2[None, :] + w3 * x3[None, :],
                axis=1,
            )

        scales = tl.load(scale_ptr + o_offs, mask=o_mask, other=1.0).to(tl.float32)
        out = acc * scales
        if HAS_BIAS:
            out += tl.load(bias_ptr + o_offs, mask=o_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_b.to(tl.int64) * stride_yb + o_offs, out, mask=o_mask)

else:
    _ra_erf_fwd_kernel = None
    _ra_erf_bwd_kernel = None
    _fp4_2d_block_quant_kernel = None
    _hadamard_kv_quant_h16_kernel = None
    _hadamard_kv_dequant_h16_kernel = None
    _tmac_2bit_gemv_kernel = None


def _launch_ra_erf_fwd(x: torch.Tensor) -> torch.Tensor:
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out
    blk = 1024
    grid = (triton.cdiv(n, blk), 1, 1)
    args = (x_c, out, n)
    key = ("erf_f", _dev_idx(x_c.device), x_c.dtype, blk, _ptr_aligned(x_c, out), _int_spec(n))
    if not _launch_ck_direct(_EXP_Q_CK_CACHE, key, x_c.device, grid, args):
        with torch.cuda.device(x_c.device):
            ck = _ra_erf_fwd_kernel[(grid[0],)](*args, BLOCK_SIZE=blk, num_warps=4, enable_fp_fusion=True)
        if hasattr(ck, "__getitem__"):
            _store_ck(_EXP_Q_CK_CACHE, key, ck)
    return out


def _launch_ra_erf_bwd(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    g_c = g if g.is_contiguous() else g.contiguous()
    x_c = x if x.is_contiguous() else x.contiguous()
    dx = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return dx
    blk = 1024
    grid = (triton.cdiv(n, blk), 1, 1)
    args = (g_c, x_c, dx, n)
    key = ("erf_b", _dev_idx(x_c.device), g_c.dtype, x_c.dtype, blk, _ptr_aligned(g_c, x_c, dx), _int_spec(n))
    if not _launch_ck_direct(_EXP_Q_CK_CACHE, key, x_c.device, grid, args):
        with torch.cuda.device(x_c.device):
            ck = _ra_erf_bwd_kernel[(grid[0],)](*args, BLOCK_SIZE=blk, num_warps=4, enable_fp_fusion=True)
        if hasattr(ck, "__getitem__"):
            _store_ck(_EXP_Q_CK_CACHE, key, ck)
    return dx


class _TritonRaErfFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return _launch_ra_erf_fwd(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Optional[torch.Tensor]]:  # type: ignore[override]
        (x,) = ctx.saved_tensors
        return (_launch_ra_erf_bwd(grad_out, x) if ctx.needs_input_grad[0] else None,)


def triton_ra_erf(x: torch.Tensor) -> Optional[torch.Tensor]:
    if not (HAS_TRITON and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32)):
        return None
    if torch.is_grad_enabled() and x.requires_grad:
        return _TritonRaErfFn.apply(x)
    return _launch_ra_erf_fwd(x)


def triton_quantize_fp4_2d_block(weight: torch.Tensor, block_size: int = 32) -> Optional[torch.Tensor]:
    if not (
        HAS_TRITON and _fp4_2d_block_quant_kernel is not None
        and weight.is_cuda and weight.ndim == 2
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and block_size in (16, 32, 64)
    ):
        return None
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    rows, cols = w_c.shape
    out = torch.empty((rows, cols), device=w_c.device, dtype=torch.float32)
    if rows == 0 or cols == 0:
        return out
    tiles_c = 8 if (block_size == 32 and cols >= 256) else (4 if (block_size == 16 and cols >= 64) else 1)
    nw = 8 if tiles_c >= 8 else 4
    grid = (triton.cdiv(rows, block_size), triton.cdiv(cols, block_size * tiles_c), 1)
    args = (w_c, out, rows, cols, w_c.stride(0), w_c.stride(1))
    key = ("fp4_2d", _dev_idx(w_c.device), w_c.dtype, block_size, tiles_c, _ptr_aligned(w_c, out), _int_spec(rows), _int_spec(cols))
    if not _launch_ck_direct(_EXP_Q_CK_CACHE, key, w_c.device, grid, args):
        with torch.cuda.device(w_c.device):
            ck = _fp4_2d_block_quant_kernel[(grid[0], grid[1])](
                *args, BLOCK=block_size, TILES_C=tiles_c, num_warps=nw, enable_fp_fusion=True,
            )
        if hasattr(ck, "__getitem__"):
            _store_ck(_EXP_Q_CK_CACHE, key, ck)
    return out


def triton_hadamard_kv_quant_h16(tensor: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not (
        HAS_TRITON and _hadamard_kv_quant_h16_kernel is not None
        and tensor.is_cuda and getattr(torch.version, "hip", None) is None
        and tensor.shape[-1] % 16 == 0
        and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    x_c = tensor if tensor.is_contiguous() else tensor.contiguous()
    n_blocks = x_c.numel() // 16
    q = torch.empty(x_c.shape, device=x_c.device, dtype=torch.int8)
    s = torch.empty((*x_c.shape[:-1], x_c.shape[-1] // 16), device=x_c.device, dtype=torch.float32)
    if n_blocks == 0:
        return q, s
    blk_g = 64
    grid = (triton.cdiv(n_blocks, blk_g), 1, 1)
    args = (x_c, q, s, n_blocks)
    key = ("kvq_h16", _dev_idx(x_c.device), x_c.dtype, blk_g, _ptr_aligned(x_c, q, s), _int_spec(n_blocks))
    if not _launch_ck_direct(_EXP_Q_CK_CACHE, key, x_c.device, grid, args):
        with torch.cuda.device(x_c.device):
            ck = _hadamard_kv_quant_h16_kernel[(grid[0],)](*args, BLOCK_GROUPS=blk_g, num_warps=4, enable_fp_fusion=True)
        if hasattr(ck, "__getitem__"):
            _store_ck(_EXP_Q_CK_CACHE, key, ck)
    return q, s


def triton_hadamard_kv_dequant_h16(
    q_int8: torch.Tensor, scales: torch.Tensor, invert: bool, dtype: Optional[torch.dtype],
) -> Optional[torch.Tensor]:
    out_dt = dtype if dtype is not None else torch.float32
    if not (
        HAS_TRITON and _hadamard_kv_dequant_h16_kernel is not None
        and q_int8.is_cuda and scales.is_cuda and q_int8.device == scales.device
        and q_int8.dtype == torch.int8 and q_int8.shape[-1] % 16 == 0
        and out_dt in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    q_c = q_int8 if q_int8.is_contiguous() else q_int8.contiguous()
    s_c = scales if scales.is_contiguous() else scales.contiguous()
    n_blocks = q_c.numel() // 16
    out = torch.empty(q_c.shape, device=q_c.device, dtype=out_dt)
    if n_blocks == 0:
        return out
    blk_g = 64
    grid = (triton.cdiv(n_blocks, blk_g), 1, 1)
    args = (q_c, s_c, out, n_blocks)
    key = ("kvd_h16", _dev_idx(q_c.device), q_c.dtype, s_c.dtype, out_dt, bool(invert), blk_g, _ptr_aligned(q_c, s_c, out), _int_spec(n_blocks))
    if not _launch_ck_direct(_EXP_Q_CK_CACHE, key, q_c.device, grid, args):
        with torch.cuda.device(q_c.device):
            ck = _hadamard_kv_dequant_h16_kernel[(grid[0],)](
                *args, INVERT=bool(invert), BLOCK_GROUPS=blk_g, num_warps=4, enable_fp_fusion=True,
            )
        if hasattr(ck, "__getitem__"):
            _store_ck(_EXP_Q_CK_CACHE, key, ck)
    return out


def triton_tmac_2bit_gemv_lut(
    x: torch.Tensor,
    packed_weights: torch.Tensor,
    row_scales: torch.Tensor,
    in_features: int,
    bias: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if not (
        HAS_TRITON and _tmac_2bit_gemv_kernel is not None
        and x.is_cuda and packed_weights.is_cuda and row_scales.is_cuda
        and x.device == packed_weights.device == row_scales.device
        and (bias is None or (bias.is_cuda and bias.device == x.device))
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and packed_weights.dtype == torch.uint8 and packed_weights.ndim == 2
    ):
        return None
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, in_features)
    x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
    pw_c = packed_weights if packed_weights.is_contiguous() else packed_weights.contiguous()
    sc_c = row_scales if row_scales.is_contiguous() else row_scales.contiguous()
    has_bias = bias is not None
    b_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else sc_c
    B = x_c.shape[0]
    Out, packed_cols = pw_c.shape
    y = torch.empty((B, Out), device=x_c.device, dtype=x.dtype)
    if B == 0 or Out == 0:
        return y.reshape(*orig_shape, Out)
    blk_o = 16 if B <= 4 else 32
    blk_p = 128 if packed_cols >= 128 else 64
    out_tiles = triton.cdiv(Out, blk_o)
    if out_tiles > 65535:
        return None
    grid = (B, out_tiles, 1)
    args = (x_c, pw_c, sc_c, b_c, y, B, Out, in_features, packed_cols, x_c.stride(0), pw_c.stride(0), y.stride(0))
    key = (
        "tmac2", _dev_idx(x_c.device), x_c.dtype, sc_c.dtype, b_c.dtype, has_bias, blk_o, blk_p,
        _ptr_aligned(x_c, pw_c, sc_c, b_c, y), tuple(_int_spec(v) for v in args[5:]),
    )
    if not _launch_ck_direct(_EXP_Q_CK_CACHE, key, x_c.device, grid, args):
        with torch.cuda.device(x_c.device):
            ck = _tmac_2bit_gemv_kernel[(grid[0], grid[1])](
                *args, HAS_BIAS=has_bias, BLOCK_O=blk_o, BLOCK_P=blk_p, num_warps=4, enable_fp_fusion=True,
            )
        if hasattr(ck, "__getitem__"):
            _store_ck(_EXP_Q_CK_CACHE, key, ck)
    return y.reshape(*orig_shape, Out)


__all__ = [
    "triton_ra_erf",
    "triton_quantize_fp4_2d_block",
    "triton_hadamard_kv_quant_h16",
    "triton_hadamard_kv_dequant_h16",
    "triton_tmac_2bit_gemv_lut",
]
