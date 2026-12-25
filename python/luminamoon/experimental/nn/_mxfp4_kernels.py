"""Fused Triton GPU kernel and PyTorch fallback for MXFP4 E2M1 + E8M0 + 3D Weyl-Kronecker SR."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from luminamoon.nn._compat import is_triton_available

# 3D plastic-constant Weyl-Kronecker fixed-point uint32 multipliers: round(1/phi_3^k * 2^32).
_WEYL_U32_1: int = 3242174889
_WEYL_U32_2: int = 2447445414
_WEYL_U32_3: int = 1847521882
_WEYL_U32_HALF: int = 2147483648
_E2M1_MAX: float = 6.0
_F32_MAX: float = 3.4028234663852886e38
_F16_MAX: float = 65504.0

if TYPE_CHECKING:
    _mxfp4_quant_1d_kernel: Any = None
elif is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _e2m1_quantize_vec(mag, u_thresh, STOCHASTIC: tl.constexpr):
        """Maps non-negative `mag` in [0, 6] to E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}."""
        # Piecewise bracket [lo, hi] for E2M1 levels.
        lo = tl.where(
            mag < 0.5,
            0.0,
            tl.where(
                mag < 1.0,
                0.5,
                tl.where(
                    mag < 1.5,
                    1.0,
                    tl.where(
                        mag < 2.0,
                        1.5,
                        tl.where(mag < 3.0, 2.0, tl.where(mag < 4.0, 3.0, 4.0)),
                    ),
                ),
            ),
        )
        hi = tl.where(
            mag < 0.5,
            0.5,
            tl.where(
                mag < 1.0,
                1.0,
                tl.where(
                    mag < 1.5,
                    1.5,
                    tl.where(
                        mag < 2.0,
                        2.0,
                        tl.where(mag < 3.0, 3.0, tl.where(mag < 4.0, 4.0, 6.0)),
                    ),
                ),
            ),
        )
        frac = (mag - lo) / (hi - lo)
        if STOCHASTIC:
            return tl.where(u_thresh < frac, hi, lo)
        return tl.where(frac >= 0.5, hi, lo)

    @triton.jit
    def _mxfp4_quant_1d_kernel(
        x_ptr,
        out_ptr,
        rows,
        cols,
        stride_r,
        stride_or,
        step_idx,
        STOCHASTIC: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_K: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        # Grid: (cdiv(rows, ROWS_PER_CTA), cols // BLOCK_K)
        pid_r = tl.program_id(0)
        pid_k = tl.program_id(1)
        r_offs = pid_r * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_r = r_offs < rows
        mask_k = k_offs < cols
        mask_2d = mask_r[:, None] & mask_k[None, :]

        x = tl.load(
            x_ptr + r_offs[:, None].to(tl.int64) * stride_r + k_offs[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)

        # Shared E8M0 power-of-two scale per [1, BLOCK_K] block (excluding NaN/Inf).
        abs_x = tl.abs(x)
        is_nan = x != x
        is_fin = (~is_nan) & (abs_x < float("inf"))
        max_abs = tl.max(tl.where(mask_2d & is_fin, abs_x, 0.0), axis=1)
        safe_max = tl.maximum(max_abs, 1e-38)
        exp = tl.ceil(tl.log2(safe_max / 6.0))
        exp = tl.minimum(tl.maximum(exp, -126.0), 127.0)
        scale = tl.where(max_abs > 0.0, tl.exp2(exp), 1.0)
        inv_scale = 1.0 / scale

        scaled = x * inv_scale[:, None]
        sgn = tl.where(scaled < 0.0, -1.0, 1.0)
        mag = tl.minimum(tl.abs(scaled), 6.0)

        if STOCHASTIC:
            # Fixed-point uint32 3D Weyl-Kronecker phase preserves full 24-bit precision up to 2^32 steps.
            r_u = r_offs[:, None].to(tl.uint32)
            k_u = k_offs[None, :].to(tl.uint32)
            s_u = step_idx.to(tl.uint32)
            acc = (
                r_u * tl.full([1, 1], 3242174889, tl.uint32)
                + k_u * tl.full([1, 1], 2447445414, tl.uint32)
                + s_u * tl.full([1, 1], 1847521882, tl.uint32)
                + tl.full([1, 1], 2147483648, tl.uint32)
            )
            u = (acc >> 8).to(tl.float32) * (1.0 / 16777216.0)
            q_mag = _e2m1_quantize_vec(mag, u, True)
        else:
            q_mag = _e2m1_quantize_vec(mag, 0.5, False)

        out = sgn * q_mag * scale[:, None]
        if IS_FP16:
            out = tl.minimum(tl.maximum(out, -65504.0), 65504.0)
        else:
            out = tl.minimum(tl.maximum(out, -3.4028234663852886e38), 3.4028234663852886e38)
        out = tl.where(is_nan, x, out)
        tl.store(
            out_ptr + r_offs[:, None].to(tl.int64) * stride_or + k_offs[None, :],
            out,
            mask=mask_2d,
        )


def _e2m1_quantize_eager(mag: torch.Tensor, u_thresh: torch.Tensor | float, stochastic: bool) -> torch.Tensor:
    lo = torch.where(
        mag < 0.5,
        0.0,
        torch.where(
            mag < 1.0,
            0.5,
            torch.where(
                mag < 1.5,
                1.0,
                torch.where(
                    mag < 2.0,
                    1.5,
                    torch.where(mag < 3.0, 2.0, torch.where(mag < 4.0, 3.0, 4.0)),
                ),
            ),
        ),
    )
    hi = torch.where(
        mag < 0.5,
        0.5,
        torch.where(
            mag < 1.0,
            1.0,
            torch.where(
                mag < 1.5,
                1.5,
                torch.where(
                    mag < 2.0,
                    2.0,
                    torch.where(mag < 3.0, 3.0, torch.where(mag < 4.0, 4.0, 6.0)),
                ),
            ),
        ),
    )
    frac = (mag - lo) / (hi - lo)
    if stochastic:
        return torch.where(u_thresh < frac, hi, lo)
    return torch.where(frac >= 0.5, hi, lo)


def mxfp4_quantize_1d(
    x: torch.Tensor,
    *,
    block_size: int = 32,
    stochastic: bool = False,
    step: int = 0,
) -> torch.Tensor:
    """Block-scaled E8M0 + FP4 E2M1 quantization along the last dimension with optional 3D Weyl-Kronecker SR."""
    if block_size not in (16, 32):
        raise ValueError(f"MXFP4 block_size must be 16 or 32, got {block_size}.")
    if x.ndim < 1:
        raise ValueError(f"Expected >=1D tensor, got shape {tuple(x.shape)}.")
    if x.numel() == 0:
        return x.clone()

    orig_shape = x.shape
    orig_dtype = x.dtype
    cols = int(orig_shape[-1])
    x_2d = x.reshape(-1, cols).contiguous()
    rows = int(x_2d.shape[0])

    if (
        is_triton_available()
        and x_2d.is_cuda
        and cols % block_size == 0
        and orig_dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        out_2d = torch.empty_like(x_2d)
        rows_per_cta = 16 if block_size == 32 else 32
        grid = ((rows + rows_per_cta - 1) // rows_per_cta, cols // block_size)
        _mxfp4_quant_1d_kernel[grid](
            x_2d,
            out_2d,
            rows,
            cols,
            x_2d.stride(0),
            out_2d.stride(0),
            int(step) & 0xFFFFFFFF,
            STOCHASTIC=stochastic,
            IS_FP16=(orig_dtype == torch.float16),
            BLOCK_K=block_size,
            ROWS_PER_CTA=rows_per_cta,
            num_warps=4,
        )
        return out_2d.reshape(orig_shape)

    pad_c = (-cols) % block_size
    x32 = x_2d.to(torch.float32)
    if pad_c:
        x32 = torch.nn.functional.pad(x32, (0, pad_c))
    padded_cols = x32.shape[1]
    n_blk = padded_cols // block_size
    blocks = x32.reshape(rows, n_blk, block_size)

    finite_abs = torch.where(torch.isfinite(blocks), blocks.abs(), torch.zeros_like(blocks))
    max_abs = finite_abs.amax(dim=-1, keepdim=True)
    safe_max = torch.clamp(max_abs, min=1e-38)
    exp = torch.ceil(torch.log2(safe_max / _E2M1_MAX)).clamp(-126.0, 127.0)
    scale = torch.where(max_abs > 0.0, torch.pow(2.0, exp), torch.ones_like(max_abs))

    scaled = blocks / scale
    sgn = torch.where(scaled < 0.0, -1.0, 1.0)
    mag = scaled.abs().clamp(0.0, _E2M1_MAX)

    if stochastic:
        r_idx = torch.arange(rows, device=x.device, dtype=torch.int64)[:, None]
        c_idx = torch.arange(padded_cols, device=x.device, dtype=torch.int64)[None, :]
        acc = (
            r_idx * _WEYL_U32_1 + c_idx * _WEYL_U32_2 + (int(step) & 0xFFFFFFFF) * _WEYL_U32_3 + _WEYL_U32_HALF
        ) & 0xFFFFFFFF
        u = ((acc >> 8).to(torch.float32) * (1.0 / 16777216.0)).reshape(rows, n_blk, block_size)
        q_mag = _e2m1_quantize_eager(mag, u, True)
    else:
        q_mag = _e2m1_quantize_eager(mag, 0.5, False)

    q_finite = (sgn * q_mag * scale).clamp(-_F32_MAX, _F32_MAX)
    q_blocks = torch.where(torch.isnan(blocks), blocks, q_finite)
    out = q_blocks.reshape(rows, padded_cols)[:, :cols]
    if orig_dtype == torch.float16:
        out = out.clamp(-_F16_MAX, _F16_MAX)
    return out.to(orig_dtype).reshape(orig_shape)
