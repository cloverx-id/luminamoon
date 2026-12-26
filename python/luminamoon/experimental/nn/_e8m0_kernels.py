"""Fused SM-agnostic Triton kernels for blockwise E8M0 quantization and FP16-E8M0 linear scaling."""

from __future__ import annotations

from collections import OrderedDict
import math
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

_FP16_MAX = 65504.0


def _safe_cast_dtype(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Cast FP32 tensors back to target_dtype while preventing FP16 Inf/NaN overflow."""
    if target_dtype == torch.float16:
        return (
            torch.nan_to_num(tensor, nan=0.0, posinf=_FP16_MAX, neginf=-_FP16_MAX)
            .clamp(-_FP16_MAX, _FP16_MAX)
            .to(torch.float16)
        )
    return tensor.to(target_dtype)


def _e8m0_tensor_scale(
    tensor: torch.Tensor,
    *,
    k_dim: int = 1,
    clamp_exp: Tuple[float, float] = (-126.0, 126.0),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute power-of-two E8M0 scale (2^e, 2^-e) on-device with zero host sync."""
    finite_abs = torch.where(torch.isfinite(tensor), tensor.abs(), torch.zeros_like(tensor))
    max_abs = finite_abs.amax().to(torch.float32)
    headroom_shift = max(0, math.ceil(0.5 * math.log2(max(k_dim, 1) / 16384.0))) if k_dim > 16384 else 0
    safe_max = torch.clamp(max_abs, min=1e-38)
    exp = (torch.ceil(torch.log2(safe_max)) + float(headroom_shift)).clamp(clamp_exp[0], clamp_exp[1])
    is_nonzero = max_abs > 0.0
    scale = torch.where(is_nonzero, torch.pow(2.0, exp), torch.ones_like(exp))
    inv_scale = torch.where(is_nonzero, torch.pow(2.0, -exp), torch.ones_like(exp))
    return scale, inv_scale


_E8M0_CK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_FP8_SM89_CACHE: dict[int, bool] = {}

if TYPE_CHECKING:
    _quantize_e8m0_kernel: Any = None
    _e8m0_absmax_u32_kernel: Any = None
    _e8m0_scale_to_fp16_kernel: Any = None
    _e8m0_unscale_bias_cast_kernel: Any = None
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

    @triton.jit
    def _e8m0_absmax_u32_kernel(
        x_ptr,
        max_u32_ptr,
        numel,
        IS_FP16: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f32_max = tl.full((), 3.4028235e38, tl.float32)
        fp16_max = tl.full((), 65504.0, tl.float32)
        abs_x = tl.abs(x)
        is_nan = x != x
        is_inf = abs_x > f32_max
        if IS_FP16:
            # Matches nan_to_num(nan=0, posinf=65504, neginf=-65504) before amax.
            clean_abs = tl.where(is_nan, 0.0, tl.where(is_inf, fp16_max, abs_x))
        else:
            clean_abs = tl.where(is_nan | is_inf, 0.0, abs_x)
        blk_max = tl.max(clean_abs, axis=0)
        # Positive IEEE-754 float32 bit patterns preserve total order under unsigned int32 max.
        blk_bits = blk_max.to(tl.uint32, bitcast=True)
        tl.atomic_max(max_u32_ptr, blk_bits)

    @triton.jit
    def _e8m0_scale_to_fp16_kernel(
        x_ptr,
        max_u32_ptr,
        out_ptr,
        scale_ptr,
        numel,
        headroom_shift,
        EXP_LO: tl.constexpr,
        EXP_HI: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        max_bits = tl.load(max_u32_ptr)
        max_abs = max_bits.to(tl.float32, bitcast=True)
        safe_max = tl.maximum(max_abs, tl.full((), 1e-38, tl.float32))
        exp_raw = tl.ceil(tl.log2(safe_max)) + headroom_shift
        exp_val = tl.minimum(tl.maximum(exp_raw, tl.full((), EXP_LO, tl.float32)), tl.full((), EXP_HI, tl.float32))
        is_nz = max_abs > 0.0
        scale = tl.where(is_nz, tl.exp2(exp_val), tl.full((), 1.0, tl.float32))
        inv_scale = tl.where(is_nz, tl.exp2(-exp_val), tl.full((), 1.0, tl.float32))
        if pid == 0:
            tl.store(scale_ptr, scale)

        offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f32_max = tl.full((), 3.4028235e38, tl.float32)
        fp16_max = tl.full((), 65504.0, tl.float32)
        is_nan = x != x
        is_posinf = x > f32_max
        is_neginf = x < -f32_max
        if IS_FP16:
            clean = tl.where(is_nan, 0.0, tl.where(is_posinf, fp16_max, tl.where(is_neginf, -fp16_max, x)))
            inv_s16 = inv_scale.to(tl.float16).to(tl.float32)
            scaled = tl.minimum(tl.maximum(clean * inv_s16, -fp16_max), fp16_max)
        else:
            clean = tl.where(is_nan | is_posinf | is_neginf, 0.0, x)
            scaled = tl.minimum(tl.maximum(clean * inv_scale, -fp16_max), fp16_max)
        tl.store(out_ptr + offs, scaled.to(tl.float16), mask=mask)

    @triton.jit
    def _e8m0_unscale_bias_cast_kernel(
        yq_ptr,
        s1_ptr,
        s2_ptr,
        bias_ptr,
        out_ptr,
        numel,
        n_cols,
        HAS_BIAS: tl.constexpr,
        OUT_IS_FP16: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        s1 = tl.load(s1_ptr).to(tl.float32)
        s2 = tl.load(s2_ptr).to(tl.float32)
        comb = s1 * s2
        f32_max = tl.full((), 3.4028235e38, tl.float32)
        use_comb = (comb == comb) & (tl.abs(comb) <= f32_max) & (comb != 0.0)

        yq = tl.load(yq_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.where(use_comb, yq * tl.where(use_comb, comb, 1.0), (yq * s1) * s2)
        if HAS_BIAS:
            col = offs % n_cols
            b = tl.load(bias_ptr + col, mask=mask, other=0.0).to(tl.float32)
            y = y + b

        if OUT_IS_FP16:
            fp16_max = tl.full((), 65504.0, tl.float32)
            y = tl.where(y != y, 0.0, tl.minimum(tl.maximum(y, -fp16_max), fp16_max))
            tl.store(out_ptr + offs, y.to(tl.float16), mask=mask)
        else:
            tl.store(out_ptr + offs, y, mask=mask)

else:
    _quantize_e8m0_kernel = None
    _e8m0_absmax_u32_kernel = None
    _e8m0_scale_to_fp16_kernel = None
    _e8m0_unscale_bias_cast_kernel = None


def triton_scale_tensor_to_fp16(
    tensor: torch.Tensor,
    *,
    k_dim: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused 2-kernel Triton E8M0 scale-to-FP16 (1 absmax pass + 1 scale/cast pass, 0 host sync)."""
    if not (
        HAS_TRITON
        and _e8m0_absmax_u32_kernel is not None
        and _e8m0_scale_to_fp16_kernel is not None
        and tensor.is_cuda
        and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    x_c = tensor if tensor.is_contiguous() else tensor.contiguous()
    numel = x_c.numel()
    if numel == 0:
        return (
            torch.empty(x_c.shape, dtype=torch.float16, device=x_c.device),
            torch.ones((), dtype=torch.float32, device=x_c.device),
        )
    is_fp16 = x_c.dtype == torch.float16
    headroom_shift = max(0, math.ceil(0.5 * math.log2(max(k_dim, 1) / 16384.0))) if k_dim > 16384 else 0
    exp_lo, exp_hi = (-15.0, 24.0) if is_fp16 else (-126.0, 126.0)

    max_u32 = torch.zeros((), dtype=torch.uint32, device=x_c.device)
    scale_out = torch.empty((), dtype=torch.float32, device=x_c.device)
    out = torch.empty(x_c.shape, dtype=torch.float16, device=x_c.device)

    block_size = 4096
    grid = (triton.cdiv(numel, block_size),)
    with torch.cuda.device(x_c.device):
        _e8m0_absmax_u32_kernel[grid](
            x_c, max_u32, numel, IS_FP16=is_fp16, BLOCK_SIZE=block_size, num_warps=8,
        )
        _e8m0_scale_to_fp16_kernel[grid](
            x_c, max_u32, out, scale_out, numel, float(headroom_shift),
            EXP_LO=exp_lo, EXP_HI=exp_hi, IS_FP16=is_fp16, BLOCK_SIZE=block_size, num_warps=8,
        )
    return out, scale_out


def triton_unscale_bias_cast(
    y_q: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    bias: Optional[torch.Tensor],
    target_dtype: torch.dtype,
    *,
    inplace: bool = False,
) -> Optional[torch.Tensor]:
    """Fused 1-pass Triton unscale (`y_q * s1 * s2 + bias`) + safe cast without FP32 intermediates."""
    if not (
        HAS_TRITON
        and _e8m0_unscale_bias_cast_kernel is not None
        and y_q.is_cuda
        and target_dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    y_c = y_q if y_q.is_contiguous() else y_q.contiguous()
    numel = y_c.numel()
    out = y_c if (inplace and y_c.dtype == target_dtype) else torch.empty(y_c.shape, dtype=target_dtype, device=y_c.device)
    if numel == 0:
        return out
    has_bias = bias is not None
    b_c = bias.contiguous() if (bias is not None and not bias.is_contiguous()) else (bias if bias is not None else s1)
    n_cols = int(y_c.shape[-1]) if y_c.ndim >= 1 else 1
    block_size = 4096
    grid = (triton.cdiv(numel, block_size),)
    with torch.cuda.device(y_c.device):
        _e8m0_unscale_bias_cast_kernel[grid](
            y_c, s1, s2, b_c, out, numel, n_cols,
            HAS_BIAS=has_bias, OUT_IS_FP16=(target_dtype == torch.float16),
            BLOCK_SIZE=block_size, num_warps=8,
        )
    return out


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
    m, k = int(x2d.shape[0]), int(x2d.shape[-1])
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
    scaled_mm = getattr(torch, "_scaled_mm")
    try:
        out = scaled_mm(
            x_fp8, w_fp8.t(), scale_a=sx, scale_b=sw, bias=b_tc, out_dtype=orig_dtype,
        )
    except Exception:
        return None
    return out.reshape(out_shape)


__all__ = [
    "_FP16_MAX",
    "_e8m0_tensor_scale",
    "_safe_cast_dtype",
    "triton_fp8_scaled_linear_fwd",
    "triton_quantize_e8m0_tensor",
    "triton_scale_tensor_to_fp16",
    "triton_unscale_bias_cast",
]
