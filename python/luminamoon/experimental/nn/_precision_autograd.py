from __future__ import annotations

import math
from typing import Any, Literal, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.grad import conv2d_input, conv2d_weight

from .._quant_common import _get_grid
from ._e8m0_kernels import triton_fp8_scaled_linear_fwd, triton_quantize_e8m0_tensor
from .hadamard import hadamard_transform

PrecisionMode = Literal["auto", "w8a8g8", "w4a8g8", "w4a4g8", "w4a4g4", "fp16_e8m0"]
ResolvedPrecisionMode = Literal["w8a8g8", "w4a8g8", "w4a4g8", "w4a4g4", "fp16_e8m0"]
_VALID_MODES = frozenset({"auto", "w8a8g8", "w4a8g8", "w4a4g8", "w4a4g4", "fp16_e8m0"})
_FP16_MAX = 65504.0
_HAS_NATIVE_FP8_DTYPE = hasattr(torch, "float8_e4m3fn")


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


def _scale_tensor_to_fp16(tensor: torch.Tensor, *, k_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale tensor by an E8M0 power of two into FP16 without allocating FP32 copies for FP16 inputs."""
    if tensor.numel() == 0:
        return tensor.to(torch.float16), torch.ones((), dtype=torch.float32, device=tensor.device)
    if tensor.dtype == torch.float16:
        # 2^(-exp) is exact in IEEE-754 FP16 for all integers exp in [-15, 24] (down to 2^-24 subnormal),
        # leaving headroom_shift intact for large reduction dimensions up to k_dim ~ 1e9.
        clean = torch.nan_to_num(tensor, nan=0.0, posinf=_FP16_MAX, neginf=-_FP16_MAX)
        scale, inv_scale = _e8m0_tensor_scale(clean, k_dim=k_dim, clamp_exp=(-15.0, 24.0))
        return (clean * inv_scale.to(torch.float16)).clamp(-_FP16_MAX, _FP16_MAX), scale
    scale, inv_scale = _e8m0_tensor_scale(tensor, k_dim=k_dim)
    clean32 = torch.nan_to_num(tensor.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (clean32 * inv_scale).clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16), scale


def quantize_e8m0_tensor(
    x: torch.Tensor,
    fmt: str,
    block_size: int = 32,
    *,
    stochastic: bool = False,
) -> torch.Tensor:
    """Scale-resilient E8M0 (power-of-two shared exponent) block quantization.

    Rescales each block by ``2^e`` before quantizing to FP16, FP8 E4M3, or FP4 E2M1 so
    values across 1e-20..1e+20 remain finite without a GradScaler.
    """
    orig_shape = x.shape
    numel = int(x.numel())
    if numel == 0:
        return x.to(torch.float32)
    if not stochastic and x.is_cuda and fmt in ("fp4", "fp8", "fp16"):
        fused = triton_quantize_e8m0_tensor(x, fmt, block_size=block_size)
        if fused is not None:
            return fused
    if not stochastic and x.device.type == "cpu" and fmt in ("fp4", "fp4_e2m1", "fp16"):
        from luminamoon.nn._simd_ops import _cpu_quantize_e8m0
        fused = _cpu_quantize_e8m0(x, fmt, block_size)
        if fused is not None:
            return fused
    flat = x.reshape(-1).to(torch.float32)

    pad = (-numel) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)

    _f32_max = float(torch.finfo(torch.float32).max)
    is_nan = torch.isnan(blocks)
    finite_blocks = torch.where(torch.isfinite(blocks), blocks, torch.zeros_like(blocks))
    max_abs = finite_blocks.abs().amax(dim=-1, keepdim=True)
    if fmt == "fp16":
        # Keep block peak near 1.0 in FP16 so both 1e-20 and 1e+20 avoid overflow/underflow.
        safe_max = torch.clamp(max_abs, min=1e-38)
        exp = torch.ceil(torch.log2(safe_max)).clamp(-126.0, 126.0)
        scale = torch.where(max_abs > 0.0, torch.pow(2.0, exp), torch.ones_like(max_abs))
        q_scaled = torch.clamp(blocks / scale, -65504.0, 65504.0).to(torch.float16).to(torch.float32)
        out = torch.where(is_nan, blocks, torch.clamp(q_scaled * scale, -_f32_max, _f32_max))
        return out.reshape(-1)[:numel].reshape(orig_shape)

    if fmt == "fp8" and not stochastic and _HAS_NATIVE_FP8_DTYPE:
        safe_max = torch.clamp(max_abs, min=1e-38)
        exp = torch.ceil(torch.log2(safe_max / 448.0)).clamp(-126.0, 127.0)
        scale = torch.where(max_abs > 0.0, torch.pow(2.0, exp), torch.ones_like(max_abs))
        q_fp8 = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
        deq = torch.clamp(q_fp8 * scale, -_f32_max, _f32_max)
        out = torch.where(is_nan, blocks, deq)
        return out.reshape(-1)[:numel].reshape(orig_shape)

    grid = _get_grid(fmt, x.device)
    max_grid = float(grid[-1].item())
    safe_max = torch.clamp(max_abs, min=1e-38)
    exp = torch.ceil(torch.log2(safe_max / max_grid)).clamp(-126.0, 127.0)
    scale = torch.where(max_abs > 0.0, torch.pow(2.0, exp), torch.ones_like(max_abs))

    scaled = blocks / scale
    sgn = torch.where(scaled < 0.0, -1.0, 1.0)
    mag = scaled.abs().clamp(0.0, max_grid)

    idx_hi = torch.searchsorted(grid, mag, right=True).clamp(1, int(grid.numel()) - 1)
    idx_lo = idx_hi - 1
    lo = grid[idx_lo]
    hi = grid[idx_hi]
    frac = ((mag - lo) / (hi - lo).clamp(min=1e-38)).clamp(0.0, 1.0)
    if stochastic:
        q_mag = torch.where(torch.rand_like(frac) < frac, hi, lo)
    else:
        q_mag = torch.where(frac >= 0.5, hi, lo)

    deq = torch.clamp(sgn * q_mag * scale, -_f32_max, _f32_max)
    out = torch.where(is_nan, blocks, deq)
    return out.reshape(-1)[:numel].reshape(orig_shape)


def _mode_formats(mode: PrecisionMode) -> Tuple[str, str, str]:
    if mode == "w8a8g8":
        return ("fp8", "fp8", "fp8")
    if mode == "w4a8g8":
        return ("fp4", "fp8", "fp8")
    if mode == "w4a4g8":
        return ("fp4", "fp4", "fp8")
    if mode == "w4a4g4":
        return ("fp4", "fp4", "fp4")
    return ("fp16", "fp16", "fp16")


def _combine_scales_mul(y_q: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Multiply quantized matmul output by two power-of-two scales without cross-scale overflow or underflow."""
    combined = s1 * s2
    use_combined = torch.isfinite(combined) & (combined != 0.0)
    safe_combined = torch.where(use_combined, combined, torch.ones_like(combined))
    return torch.where(use_combined, y_q * safe_combined, (y_q * s1) * s2)


class _ScaleResilientLinearFP16Fn(torch.autograd.Function):
    """E8M0 power-of-two FP16 Tensor Core linear path without GradScaler or FP32 copies of FP16 inputs."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        k_dim = int(x.shape[-1])
        x_q, sx = _scale_tensor_to_fp16(x, k_dim=k_dim)
        w_q, sw = _scale_tensor_to_fp16(weight, k_dim=k_dim)

        if x.is_cuda:
            y_q = F.linear(x_q, w_q, None).to(torch.float32)
        else:
            y_q = F.linear(x_q.to(torch.float32), w_q.to(torch.float32), None)

        out = _combine_scales_mul(y_q, sx, sw)
        if bias is not None:
            out = out + bias.to(torch.float32)

        ctx.save_for_backward(x, weight)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return _safe_cast_dtype(out, orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        x, weight = ctx.saved_tensors
        k_dx = int(weight.shape[0])
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
        k_dw = int(dy_2d.shape[0])

        dy_q, sg = _scale_tensor_to_fp16(grad_output, k_dim=max(k_dx, k_dw))
        use_fp16_gemm = x.is_cuda

        grad_x = None
        if ctx.needs_input_grad[0]:
            w_q, sw = _scale_tensor_to_fp16(weight, k_dim=k_dx)
            if use_fp16_gemm:
                dx_q = torch.matmul(dy_q, w_q).to(torch.float32)
            else:
                dx_q = torch.matmul(dy_q.to(torch.float32), w_q.to(torch.float32))
            grad_x = _safe_cast_dtype(_combine_scales_mul(dx_q, sg, sw), x.dtype)

        grad_w = None
        if ctx.needs_input_grad[1]:
            x_q, sx = _scale_tensor_to_fp16(x, k_dim=k_dw)
            dy_q_2d = dy_q.reshape(-1, dy_q.shape[-1])
            x_q_2d = x_q.reshape(-1, x_q.shape[-1])
            if use_fp16_gemm:
                dw_q = torch.matmul(dy_q_2d.transpose(0, 1), x_q_2d).to(torch.float32)
            else:
                dw_q = torch.matmul(dy_q_2d.to(torch.float32).transpose(0, 1), x_q_2d.to(torch.float32))
            grad_w = _safe_cast_dtype(_combine_scales_mul(dw_q, sg, sx), weight.dtype)

        grad_b = None
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            grad_b = _safe_cast_dtype(dy_2d.to(torch.float32).sum(dim=0), ctx.bias_dtype)

        return grad_x, grad_w, grad_b


class _ScaleResilientLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        smooth_scale: Optional[torch.Tensor],
        w_fmt: str,
        a_fmt: str,
        g_fmt: str,
        block_size: int,
        use_hadamard: bool,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x32 = x.to(torch.float32)
        w32 = weight.to(torch.float32)

        # Exact algebraic diagonal rescaling: (x / s) @ (W * s)^T == x @ W^T.
        if smooth_scale is not None:
            x32 = x32 / smooth_scale
            w32 = w32 * smooth_scale

        can_h16 = use_hadamard and (x32.shape[-1] % 16 == 0)
        if can_h16:
            x_rot = hadamard_transform(x32, block_size=16)
            w_rot = hadamard_transform(w32, block_size=16)
        else:
            x_rot = x32
            w_rot = w32

        out = triton_fp8_scaled_linear_fwd(x_rot, w_rot, bias, orig_dtype) if (can_h16 and w_fmt == "fp8" and a_fmt == "fp8") else None
        if out is None:
            x_q = quantize_e8m0_tensor(x_rot, a_fmt, block_size=block_size, stochastic=False)
            w_q = quantize_e8m0_tensor(w_rot, w_fmt, block_size=block_size, stochastic=False)
            # BF16 preserves normal FP8/FP4 E8M0 values without mantissa truncation while using BF16 Tensor Cores on CUDA.
            if x.is_cuda and orig_dtype == torch.bfloat16:
                b_tc = bias.to(torch.bfloat16) if bias is not None else None
                out = F.linear(x_q.to(torch.bfloat16), w_q.to(torch.bfloat16), b_tc).to(torch.float32)
            else:
                b32 = bias.to(torch.float32) if bias is not None else None
                out = F.linear(x_q, w_q, b32)

        ctx.save_for_backward(x, weight)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.w_fmt = w_fmt
        ctx.a_fmt = a_fmt
        ctx.g_fmt = g_fmt
        ctx.block_size = block_size
        ctx.use_smooth_bwd = smooth_scale is not None
        ctx.orig_dtype = orig_dtype
        return _safe_cast_dtype(out, orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        x, weight = ctx.saved_tensors
        dy32 = quantize_e8m0_tensor(
            grad_output.to(torch.float32),
            ctx.g_fmt,
            block_size=ctx.block_size,
            stochastic=True,
        )
        w32 = weight.to(torch.float32)
        x32 = x.to(torch.float32)
        use_bf16_tc = x.is_cuda and ctx.orig_dtype == torch.bfloat16
        dy_2d = dy32.reshape(-1, dy32.shape[-1])

        grad_x = None
        grad_w = None
        if ctx.use_smooth_bwd:
            # Decoupled exact per-column normalization prevents a single outlier channel from
            # crushing the remaining channels in the E8M0 block without trading off X vs W range.
            if ctx.needs_input_grad[0]:
                sw_raw = w32.abs().amax(dim=0)
                sw = torch.where(sw_raw > 0.0, sw_raw, torch.ones_like(sw_raw))
                w_q = quantize_e8m0_tensor(w32 / sw, ctx.w_fmt, block_size=ctx.block_size, stochastic=False)
                dx_raw = (
                    torch.matmul(dy32.to(torch.bfloat16), w_q.to(torch.bfloat16)).to(torch.float32)
                    if use_bf16_tc
                    else torch.matmul(dy32, w_q)
                )
                grad_x = _safe_cast_dtype(dx_raw * sw, x.dtype)
            if ctx.needs_input_grad[1]:
                x_2d_raw = x32.reshape(-1, x32.shape[-1])
                sx_raw = x_2d_raw.abs().amax(dim=0)
                sx = torch.where(sx_raw > 0.0, sx_raw, torch.ones_like(sx_raw))
                x_q_2d = quantize_e8m0_tensor(x_2d_raw / sx, ctx.a_fmt, block_size=ctx.block_size, stochastic=False)
                dw_raw = (
                    torch.matmul(dy_2d.to(torch.bfloat16).transpose(0, 1), x_q_2d.to(torch.bfloat16)).to(torch.float32)
                    if use_bf16_tc
                    else torch.matmul(dy_2d.transpose(0, 1), x_q_2d)
                )
                grad_w = _safe_cast_dtype(dw_raw * sx, weight.dtype)
        else:
            if ctx.needs_input_grad[0]:
                w_q = quantize_e8m0_tensor(w32, ctx.w_fmt, block_size=ctx.block_size, stochastic=False)
                dx_raw = (
                    torch.matmul(dy32.to(torch.bfloat16), w_q.to(torch.bfloat16)).to(torch.float32)
                    if use_bf16_tc
                    else torch.matmul(dy32, w_q)
                )
                grad_x = _safe_cast_dtype(dx_raw, x.dtype)
            if ctx.needs_input_grad[1]:
                x_q = quantize_e8m0_tensor(x32, ctx.a_fmt, block_size=ctx.block_size, stochastic=False)
                x_2d = x_q.reshape(-1, x_q.shape[-1])
                dw_raw = (
                    torch.matmul(dy_2d.to(torch.bfloat16).transpose(0, 1), x_2d.to(torch.bfloat16)).to(torch.float32)
                    if use_bf16_tc
                    else torch.matmul(dy_2d.transpose(0, 1), x_2d)
                )
                grad_w = _safe_cast_dtype(dw_raw, weight.dtype)

        grad_b = (
            _safe_cast_dtype(dy_2d.sum(dim=0), ctx.bias_dtype)
            if ctx.bias_dtype is not None and ctx.needs_input_grad[2]
            else None
        )

        return grad_x, grad_w, grad_b, None, None, None, None, None, None


class _ScaleResilientConv2dFP16Fn(torch.autograd.Function):
    """E8M0 power-of-two FP16 Conv2d path without GradScaler (uses CUDA FP16 Tensor Cores on GPU)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        stride: Tuple[int, ...],
        padding: Any,
        dilation: Tuple[int, ...],
        groups: int,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        k_dim = int(weight.shape[1] * weight.shape[2] * weight.shape[3])
        x_q, sx = _scale_tensor_to_fp16(x, k_dim=k_dim)
        w_q, sw = _scale_tensor_to_fp16(weight, k_dim=k_dim)

        if x.is_cuda:
            y_q = F.conv2d(x_q, w_q, None, stride=stride, padding=padding, dilation=dilation, groups=groups).to(torch.float32)
        else:
            y_q = F.conv2d(
                x_q.to(torch.float32),
                w_q.to(torch.float32),
                None,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )

        out = _combine_scales_mul(y_q, sx, sw)
        if bias is not None:
            out = out + bias.to(torch.float32).view(1, -1, 1, 1)

        ctx.save_for_backward(x, weight)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.stride = stride
        ctx.padding = padding
        ctx.dilation = dilation
        ctx.groups = groups
        return _safe_cast_dtype(out, orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        x, weight = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.stride, ctx.padding, ctx.dilation, ctx.groups
        k_dx = int(weight.shape[0] * weight.shape[2] * weight.shape[3])
        k_dw = int(grad_output.shape[0] * grad_output.shape[2] * grad_output.shape[3])

        dy_q, sg = _scale_tensor_to_fp16(grad_output, k_dim=max(k_dx, k_dw))
        use_fp16_conv = x.is_cuda

        grad_x = None
        if ctx.needs_input_grad[0]:
            w_q, sw = _scale_tensor_to_fp16(weight, k_dim=k_dx)
            if use_fp16_conv:
                dx_q = conv2d_input(
                    x.shape, w_q, dy_q, stride=stride, padding=padding, dilation=dilation, groups=groups
                ).to(torch.float32)
            else:
                dx_q = conv2d_input(
                    x.shape, w_q.to(torch.float32), dy_q.to(torch.float32),
                    stride=stride, padding=padding, dilation=dilation, groups=groups,
                )
            grad_x = _safe_cast_dtype(_combine_scales_mul(dx_q, sg, sw), x.dtype)

        grad_w = None
        if ctx.needs_input_grad[1]:
            x_q, sx = _scale_tensor_to_fp16(x, k_dim=k_dw)
            if use_fp16_conv:
                dw_q = conv2d_weight(
                    x_q, weight.shape, dy_q, stride=stride, padding=padding, dilation=dilation, groups=groups
                ).to(torch.float32)
            else:
                dw_q = conv2d_weight(
                    x_q.to(torch.float32), weight.shape, dy_q.to(torch.float32),
                    stride=stride, padding=padding, dilation=dilation, groups=groups,
                )
            grad_w = _safe_cast_dtype(_combine_scales_mul(dw_q, sg, sx), weight.dtype)

        grad_b = None
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            grad_b = _safe_cast_dtype(grad_output.to(torch.float32).sum(dim=(0, 2, 3)), ctx.bias_dtype)

        return grad_x, grad_w, grad_b, None, None, None, None


class _SafeFP16CastFn(torch.autograd.Function):
    """Ensure FP16 forward outputs and backward gradients stay finite without GradScaler."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:  # type: ignore[override]
        ctx.in_dtype = x.dtype
        return _safe_cast_dtype(x, target_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return _safe_cast_dtype(grad_output.to(torch.float32), ctx.in_dtype), None
