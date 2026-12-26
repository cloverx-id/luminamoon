"""Fused Triton kernels for FP16-E8M0 linear scaling, unscaling, and safe-envelope detection."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch
import torch.nn.functional as F

from luminamoon.nn.kernels._base import HAS_TRITON, tl, triton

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


if TYPE_CHECKING:
    _e8m0_absmax_u32_kernel: Any = None
    _e8m0_scale_to_fp16_kernel: Any = None
    _e8m0_unscale_bias_cast_kernel: Any = None
    _e8m0_safe_envelope_kernel: Any = None
elif HAS_TRITON:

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
            clean_abs = tl.where(is_nan, 0.0, tl.where(is_inf, fp16_max, abs_x))
        else:
            clean_abs = tl.where(is_nan | is_inf, 0.0, abs_x)
        blk_max = tl.max(clean_abs, axis=0)
        # Positive IEEE-754 float32 bit patterns preserve total order under unsigned int32 max.
        tl.atomic_max(max_u32_ptr, blk_max.to(tl.uint32, bitcast=True))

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
        max_abs = tl.load(max_u32_ptr).to(tl.float32, bitcast=True)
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

    @triton.jit
    def _e8m0_safe_envelope_kernel(
        x_ptr,
        flag_ptr,
        numel,
        lo_lim,
        hi_lim,
        CHECK_MIN: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        # Bit 0 = unsafe (NaN/Inf or abs > hi_lim); Bit 1 = has normal magnitude >= lo_lim.
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        bad = mask & ((x != x) | (ax > hi_lim))
        if tl.sum(bad.to(tl.int32), axis=0) > 0:
            tl.atomic_or(flag_ptr, 1)
        if CHECK_MIN:
            good_mag = mask & (ax >= lo_lim)
            if tl.sum(good_mag.to(tl.int32), axis=0) > 0:
                tl.atomic_or(flag_ptr, 2)

else:
    _e8m0_absmax_u32_kernel = None
    _e8m0_scale_to_fp16_kernel = None
    _e8m0_unscale_bias_cast_kernel = None
    _e8m0_safe_envelope_kernel = None


def triton_is_safe_fp16_envelope(
    tensor: torch.Tensor,
    *,
    lo_lim: float = 0.015625,
    hi_lim: float = 32.0,
    require_min: bool = True,
) -> bool:
    """Single-pass read-only check verifying an FP16 CUDA tensor sits in a safe non-overflowing envelope."""
    if not (
        HAS_TRITON
        and _e8m0_safe_envelope_kernel is not None
        and tensor.is_cuda
        and tensor.dtype == torch.float16
    ):
        return False
    numel = tensor.numel()
    if numel == 0:
        return True
    x_c = tensor if tensor.is_contiguous() else tensor.contiguous()
    flag = torch.zeros((), dtype=torch.int32, device=x_c.device)
    grid = (triton.cdiv(numel, 4096),)
    with torch.cuda.device(x_c.device):
        _e8m0_safe_envelope_kernel[grid](
            x_c, flag, numel, float(lo_lim), float(hi_lim),
            CHECK_MIN=require_min, BLOCK_SIZE=4096, num_warps=8,
        )
    val = int(flag.item())
    return (val == 2) if require_min else (val == 0)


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


def _combine_scales_mul(y_q: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Multiply quantized matmul output by two power-of-two scales without cross-scale overflow or underflow."""
    combined = s1 * s2
    use_combined = torch.isfinite(combined) & (combined != 0.0)
    safe_combined = torch.where(use_combined, combined, torch.ones_like(combined))
    return torch.where(use_combined, y_q * safe_combined, (y_q * s1) * s2)


def _scale_tensor_to_fp16(tensor: torch.Tensor, *, k_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale tensor by an E8M0 power of two into FP16 without allocating FP32 copies for FP16 inputs."""
    if tensor.numel() == 0:
        return tensor.to(torch.float16), torch.ones((), dtype=torch.float32, device=tensor.device)
    if tensor.is_cuda:
        fused = triton_scale_tensor_to_fp16(tensor, k_dim=k_dim)
        if fused is not None:
            return fused
    if tensor.dtype == torch.float16:
        clean = torch.nan_to_num(tensor, nan=0.0, posinf=_FP16_MAX, neginf=-_FP16_MAX)
        scale, inv_scale = _e8m0_tensor_scale(clean, k_dim=k_dim, clamp_exp=(-15.0, 24.0))
        return (clean * inv_scale.to(torch.float16)).clamp(-_FP16_MAX, _FP16_MAX), scale
    scale, inv_scale = _e8m0_tensor_scale(tensor, k_dim=k_dim)
    clean32 = torch.nan_to_num(tensor.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (clean32 * inv_scale).clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16), scale


def _unscale_and_cast(
    y_q: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, bias: Optional[torch.Tensor], target_dtype: torch.dtype,
) -> torch.Tensor:
    if y_q.is_cuda:
        out = triton_unscale_bias_cast(y_q, s1, s2, bias, target_dtype, inplace=True)
        if out is not None:
            return out
    out_f32 = _combine_scales_mul(y_q.to(torch.float32), s1, s2)
    if bias is not None:
        out_f32 = out_f32 + bias.to(torch.float32)
    return _safe_cast_dtype(out_f32, target_dtype)


class _ScaleResilientLinearFP16Fn(torch.autograd.Function):
    """E8M0 power-of-two FP16 Tensor Core linear path with safe-envelope fast-path and fused Triton fallback."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:  # type: ignore[override]
        orig_dtype = x.dtype
        k_dim = int(x.shape[-1])
        fast_fp16 = (
            x.is_cuda
            and orig_dtype == torch.float16
            and weight.dtype == torch.float16
            and (bias is None or bias.dtype == torch.float16)
            and k_dim <= 16384
            and triton_is_safe_fp16_envelope(x)
            and triton_is_safe_fp16_envelope(weight)
        )
        if fast_fp16:
            y_fast = F.linear(x, weight, bias)
            if triton_is_safe_fp16_envelope(y_fast, hi_lim=65000.0, require_min=False):
                ctx.save_for_backward(x, weight)
                ctx.fast_fp16 = True
                ctx.fwd_k_dim = k_dim
                ctx.bias_dtype = bias.dtype if bias is not None else None
                return y_fast

        x_q, sx = _scale_tensor_to_fp16(x, k_dim=k_dim)
        w_q, sw = _scale_tensor_to_fp16(weight, k_dim=k_dim)
        y_q = F.linear(x_q, w_q, None) if x.is_cuda else F.linear(x_q.to(torch.float32), w_q.to(torch.float32), None)
        out = _unscale_and_cast(y_q, sx, sw, bias, orig_dtype)
        ctx.save_for_backward(x, weight, x_q, sx, w_q, sw)
        ctx.fast_fp16 = False
        ctx.fwd_k_dim = k_dim
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        if ctx.fast_fp16:
            x, weight = ctx.saved_tensors
            x_q_saved = sx_saved = w_q_saved = sw_saved = None
        else:
            x, weight, x_q_saved, sx_saved, w_q_saved, sw_saved = ctx.saved_tensors
        k_dx = int(weight.shape[0])
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
        k_dw = int(dy_2d.shape[0])
        reuse_ok = (not ctx.fast_fp16) and ctx.fwd_k_dim <= 16384
        use_fp16_gemm = x.is_cuda

        dy_safe = (
            use_fp16_gemm
            and grad_output.dtype == torch.float16
            and x.dtype == torch.float16
            and weight.dtype == torch.float16
            and triton_is_safe_fp16_envelope(grad_output)
        )
        dy_q = sg = None

        grad_x = None
        if ctx.needs_input_grad[0]:
            if dy_safe and k_dx <= 16384 and triton_is_safe_fp16_envelope(weight):
                dx_fast = torch.matmul(grad_output, weight)
                if triton_is_safe_fp16_envelope(dx_fast, hi_lim=65000.0, require_min=False):
                    grad_x = dx_fast
            if grad_x is None:
                dy_q, sg = _scale_tensor_to_fp16(grad_output, k_dim=max(k_dx, k_dw))
                w_q, sw = (
                    (w_q_saved, sw_saved)
                    if (reuse_ok and k_dx <= 16384 and w_q_saved is not None and sw_saved is not None)
                    else _scale_tensor_to_fp16(weight, k_dim=k_dx)
                )
                dx_q = torch.matmul(dy_q, w_q) if use_fp16_gemm else torch.matmul(dy_q.to(torch.float32), w_q.to(torch.float32))
                grad_x = _unscale_and_cast(dx_q, sg, sw, None, x.dtype)

        grad_w = None
        if ctx.needs_input_grad[1]:
            if dy_safe and triton_is_safe_fp16_envelope(x):
                dw_fast = torch.matmul(dy_2d.transpose(0, 1), x.reshape(-1, x.shape[-1]))
                if triton_is_safe_fp16_envelope(dw_fast, hi_lim=65000.0, require_min=False):
                    grad_w = dw_fast
            if grad_w is None:
                if dy_q is None or sg is None:
                    dy_q, sg = _scale_tensor_to_fp16(grad_output, k_dim=max(k_dx, k_dw))
                x_q, sx = (
                    (x_q_saved, sx_saved)
                    if (reuse_ok and k_dw <= 16384 and x_q_saved is not None and sx_saved is not None)
                    else _scale_tensor_to_fp16(x, k_dim=k_dw)
                )
                dw_q = (
                    torch.matmul(dy_q.reshape(-1, dy_q.shape[-1]).transpose(0, 1), x_q.reshape(-1, x_q.shape[-1]))
                    if use_fp16_gemm
                    else torch.matmul(
                        dy_q.reshape(-1, dy_q.shape[-1]).to(torch.float32).transpose(0, 1),
                        x_q.reshape(-1, x_q.shape[-1]).to(torch.float32),
                    )
                )
                grad_w = _unscale_and_cast(dw_q, sg, sx, None, weight.dtype)

        grad_b = None
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            grad_b = _safe_cast_dtype(dy_2d.to(torch.float32).sum(dim=0), ctx.bias_dtype)

        return grad_x, grad_w, grad_b


__all__ = [
    "_FP16_MAX",
    "_ScaleResilientLinearFP16Fn",
    "_combine_scales_mul",
    "_e8m0_tensor_scale",
    "_safe_cast_dtype",
    "_scale_tensor_to_fp16",
    "triton_is_safe_fp16_envelope",
    "triton_scale_tensor_to_fp16",
    "triton_unscale_bias_cast",
]
