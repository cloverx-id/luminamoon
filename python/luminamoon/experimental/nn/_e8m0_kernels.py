"""Fused SM-agnostic Triton kernels for blockwise E8M0 quantization (FP4 E2M1, FP8 E4M3FN, and FP16)."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Optional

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

_E8M0_CK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_FP8_SM89_CACHE: dict[int, bool] = {}

if TYPE_CHECKING:
    _quantize_e8m0_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _quantize_e8m0_kernel(
        x_ptr,
        out_ptr,
        numel,
        FMT_CODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCKS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        TOTAL: tl.constexpr = BLOCKS_PER_CTA * BLOCK_SIZE
        offs = pid.to(tl.int64) * TOTAL + tl.arange(0, TOTAL)
        mask = offs < numel

        # 1D contiguous load/store enables 128-bit vectorized transactions before 2D block reduction.
        x_flat = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.reshape(x_flat, (BLOCKS_PER_CTA, BLOCK_SIZE))
        f32_max = tl.full((), 3.4028235e38, tl.float32)
        is_nan = x != x
        abs_x = tl.abs(x)
        is_fin = (x == x) & (abs_x <= f32_max)
        fin = tl.where(is_fin, abs_x, 0.0)
        max_abs = tl.max(fin, axis=1)
        safe_max = tl.maximum(max_abs, tl.full((), 1e-38, tl.float32))

        if FMT_CODE == 2:
            exp_raw = tl.ceil(tl.log2(safe_max / tl.full((), 6.0, tl.float32)))
            exp_val = tl.minimum(tl.maximum(exp_raw, tl.full((), -126.0, tl.float32)), tl.full((), 127.0, tl.float32))
            scale = tl.where(max_abs > 0.0, tl.exp2(exp_val), tl.full((), 1.0, tl.float32))[:, None]
            inv_scale = tl.where(max_abs > 0.0, tl.exp2(-exp_val), tl.full((), 1.0, tl.float32))[:, None]
            scaled = x * inv_scale
            sgn = tl.where(scaled < 0.0, -1.0, 1.0)
            mag = tl.minimum(tl.abs(scaled), tl.full((), 6.0, tl.float32))
            q_mag = tl.where(
                mag < 0.25, 0.0,
                tl.where(
                    mag < 0.75, 0.5,
                    tl.where(
                        mag < 1.25, 1.0,
                        tl.where(
                            mag < 1.75, 1.5,
                            tl.where(
                                mag < 2.5, 2.0,
                                tl.where(mag < 3.5, 3.0, tl.where(mag < 5.0, 4.0, 6.0)),
                            ),
                        ),
                    ),
                ),
            )
            deq = tl.minimum(tl.maximum(sgn * q_mag * scale, -f32_max), f32_max)
        elif FMT_CODE == 1:
            exp_raw = tl.ceil(tl.log2(safe_max / tl.full((), 448.0, tl.float32)))
            exp_val = tl.minimum(tl.maximum(exp_raw, tl.full((), -126.0, tl.float32)), tl.full((), 127.0, tl.float32))
            scale = tl.where(max_abs > 0.0, tl.exp2(exp_val), tl.full((), 1.0, tl.float32))[:, None]
            inv_scale = tl.where(max_abs > 0.0, tl.exp2(-exp_val), tl.full((), 1.0, tl.float32))[:, None]
            fp8_max = tl.full((), 448.0, tl.float32)
            q_scaled = tl.minimum(tl.maximum(x * inv_scale, -fp8_max), fp8_max).to(
                tl.float8e4nv, fp_downcast_rounding="rtne"
            ).to(tl.float32)
            deq = tl.minimum(tl.maximum(q_scaled * scale, -f32_max), f32_max)
        else:
            exp_raw = tl.ceil(tl.log2(safe_max))
            exp_val = tl.minimum(tl.maximum(exp_raw, tl.full((), -126.0, tl.float32)), tl.full((), 126.0, tl.float32))
            scale = tl.where(max_abs > 0.0, tl.exp2(exp_val), tl.full((), 1.0, tl.float32))[:, None]
            inv_scale = tl.where(max_abs > 0.0, tl.exp2(-exp_val), tl.full((), 1.0, tl.float32))[:, None]
            fp16_max = tl.full((), 65504.0, tl.float32)
            q_scaled = tl.minimum(tl.maximum(x * inv_scale, -fp16_max), fp16_max).to(tl.float16).to(tl.float32)
            deq = tl.minimum(tl.maximum(q_scaled * scale, -f32_max), f32_max)

        out = tl.where(is_nan, x, deq)
        tl.store(out_ptr + offs, tl.reshape(out, (TOTAL,)), mask=mask)

else:
    _quantize_e8m0_kernel = None


def triton_quantize_e8m0_tensor(
    x: torch.Tensor,
    fmt: str,
    block_size: int = 32,
) -> Optional[torch.Tensor]:
    """Single-pass Triton E8M0 block quantizer for CUDA FP4 E2M1, FP8 E4M3FN, and FP16 formats."""
    if not (
        HAS_TRITON
        and _quantize_e8m0_kernel is not None
        and x.is_cuda
        and fmt in ("fp4", "fp8", "fp16")
        and (fmt != "fp8" or hasattr(tl, "float8e4nv"))
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and block_size in (16, 32, 64, 128)
    ):
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    numel = x_c.numel()
    out = torch.empty(x_c.shape, device=x_c.device, dtype=torch.float32)
    if numel == 0:
        return out
    fmt_code = 2 if fmt == "fp4" else (1 if fmt == "fp8" else 0)
    blocks_per_cta = max(1, 1024 // block_size)
    n_blocks = triton.cdiv(numel, block_size)
    grid = (triton.cdiv(n_blocks, blocks_per_cta), 1, 1)
    args = (x_c, out, numel)
    key = (
        "e8m0", _dev_idx(x_c.device), x_c.dtype, fmt_code, block_size, blocks_per_cta,
        _ptr_aligned(x_c, out), _int_spec(numel),
    )
    if not _launch_ck_direct(_E8M0_CK_CACHE, key, x_c.device, grid, args):
        with torch.cuda.device(x_c.device):
            ck = _quantize_e8m0_kernel[(grid[0],)](
                *args, FMT_CODE=fmt_code, BLOCK_SIZE=block_size, BLOCKS_PER_CTA=blocks_per_cta,
                num_warps=4, enable_fp_fusion=True,
            )
        if hasattr(ck, "__getitem__"):
            _store_ck(_E8M0_CK_CACHE, key, ck)
    return out


def triton_fp8_scaled_linear_fwd(
    x_rot: torch.Tensor,
    w_rot: torch.Tensor,
    bias: Optional[torch.Tensor],
    orig_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """FP8 Tensor Core GEMM on sm_89+ via torch._scaled_mm with power-of-two E8M0 scales."""
    if not (
        x_rot.is_cuda
        and getattr(torch.version, "hip", None) is None
        and orig_dtype in (torch.bfloat16, torch.float16)
        and hasattr(torch, "_scaled_mm")
        and hasattr(torch, "float8_e4m3fn")
    ):
        return None
    idx = _dev_idx(x_rot.device)
    has_fp8_tc = _FP8_SM89_CACHE.get(idx)
    if has_fp8_tc is None:
        try:
            has_fp8_tc = torch.cuda.get_device_capability(idx) >= (8, 9)
        except Exception:
            has_fp8_tc = False
        _FP8_SM89_CACHE[idx] = has_fp8_tc
    if not has_fp8_tc:
        return None

    out_shape = (*x_rot.shape[:-1], int(w_rot.shape[0]))
    x2d = x_rot.reshape(-1, int(x_rot.shape[-1]))
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    n = int(w_rot.shape[0])
    if m < 256 or k < 1024 or n < 1024 or (m % 16) != 0 or (k % 16) != 0 or (n % 16) != 0:
        return None

    x_fin = torch.where(torch.isfinite(x2d), x2d.abs(), torch.zeros_like(x2d))
    w_fin = torch.where(torch.isfinite(w_rot), w_rot.abs(), torch.zeros_like(w_rot))
    mx = x_fin.amax()
    mw = w_fin.amax()
    ex = torch.ceil(torch.log2(torch.clamp(mx, min=1e-38) / 448.0)).clamp(-126.0, 127.0)
    ew = torch.ceil(torch.log2(torch.clamp(mw, min=1e-38) / 448.0)).clamp(-126.0, 127.0)
    sx = torch.where(mx > 0.0, torch.pow(2.0, ex), torch.ones_like(ex)).to(torch.float32)
    sw = torch.where(mw > 0.0, torch.pow(2.0, ew), torch.ones_like(ew)).to(torch.float32)

    x_fp8 = (x2d / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    w_fp8 = (w_rot / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    b_tc = bias.to(orig_dtype).contiguous() if bias is not None else None
    scaled_mm = getattr(torch, "_scaled_mm", None)
    if scaled_mm is None:
        return None
    try:
        out = scaled_mm(
            x_fp8, w_fp8.t(), scale_a=sx, scale_b=sw, bias=b_tc, out_dtype=orig_dtype,
        )
    except Exception:
        return None
    return out.reshape(out_shape)


__all__ = ["triton_fp8_scaled_linear_fwd", "triton_quantize_e8m0_tensor"]
