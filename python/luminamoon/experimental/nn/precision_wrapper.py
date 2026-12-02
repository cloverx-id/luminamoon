from __future__ import annotations

import math
import threading
from typing import Any, Dict, Literal, Optional, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.grad import conv2d_input, conv2d_weight

from .._capabilities import LowBitCapabilities, detect_lowbit_capabilities
from .._warnings import warn_experimental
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


def _infer_module_device(
    module: nn.Module,
    device: Optional[torch.device | str] = None,
) -> Optional[torch.device | str]:
    if device is not None:
        return device
    for p in module.parameters():
        return p.device
    for b in module.buffers():
        return b.device
    return None


def _resolve_precision_mode(
    mode: PrecisionMode,
    device: Optional[torch.device | str] = None,
) -> Tuple[ResolvedPrecisionMode, LowBitCapabilities]:
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {sorted(_VALID_MODES)}.")
    caps = detect_lowbit_capabilities(device)
    if mode == "auto":
        return caps.recommended_linear_mode, caps
    return mode, caps

_FP4_POS_LIST = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _build_fp8_pos_list() -> list[float]:
    vals = [0.0]
    for m in range(1, 8):
        vals.append((2.0 ** -6) * (m / 8.0))
    for e in range(1, 16):
        for m in range(8):
            if e == 15 and m == 7:
                continue
            vals.append((2.0 ** (e - 7)) * (1.0 + m / 8.0))
    vals.sort()
    return vals


_FP8_POS_LIST = _build_fp8_pos_list()
_GRID_CACHE_LOCK = threading.Lock()
_GRID_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}


def _get_grid(kind: str, device: torch.device) -> torch.Tensor:
    key = (kind, str(device))
    with _GRID_CACHE_LOCK:
        g = _GRID_CACHE.get(key)
    if g is None:
        g = torch.tensor(_FP8_POS_LIST if kind == "fp8" else _FP4_POS_LIST, dtype=torch.float32, device=device)
        with _GRID_CACHE_LOCK:
            _GRID_CACHE[key] = g
    return g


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
    flat = x.reshape(-1).to(torch.float32)
    numel = int(flat.numel())
    if numel == 0:
        return x.to(torch.float32)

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

        x_q = quantize_e8m0_tensor(x_rot, a_fmt, block_size=block_size, stochastic=False)
        w_q = quantize_e8m0_tensor(w_rot, w_fmt, block_size=block_size, stochastic=False)

        # BF16 preserves normal FP8/FP4 E8M0 values without mantissa truncation while using BF16 Tensor Cores on CUDA.
        use_bf16_tc = x.is_cuda and orig_dtype == torch.bfloat16
        if use_bf16_tc:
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


class ScaleResilientLinear(nn.Module):
    """Experimental E8M0 precision wrapper for external nn.Linear modules.

    Supports automatic hardware selection (``mode="auto"``), mixed FP8/FP4 formats,
    and FP16-safe E8M0 scaling (``mode="fp16_e8m0"``) without a GradScaler while
    exposing ``.weight`` and ``.bias`` directly.
    """

    def __init__(
        self,
        linear: nn.Linear,
        *,
        mode: PrecisionMode = "auto",
        block_size: int = 32,
        use_hadamard: bool = True,
        smooth_diag: bool = True,
        ema_decay: float = 0.95,
        warn: bool = True,
    ) -> None:
        super().__init__()
        resolved_mode, _ = _resolve_precision_mode(mode, linear.weight.device)
        warn_experimental(
            "luminamoon.experimental.nn.ScaleResilientLinear",
            f"Wrapping nn.Linear in mode={resolved_mode!r} (requested={mode!r}).",
            warn=warn,
            stacklevel=3,
        )
        self.linear = linear
        self.requested_mode: PrecisionMode = mode
        self.mode: ResolvedPrecisionMode = resolved_mode
        self.block_size = int(block_size)
        self.use_hadamard = bool(use_hadamard)
        self.smooth_diag = bool(smooth_diag)
        self.ema_decay = float(ema_decay)

        in_features = int(linear.in_features)
        dev = linear.weight.device
        self.register_buffer("_act_ema", torch.ones(in_features, dtype=torch.float32, device=dev))
        self.register_buffer("_ema_ready", torch.tensor(False, dtype=torch.bool, device=dev))

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("weight", "bias") and "linear" in self.__dict__.get("_modules", {}):
            setattr(self._modules["linear"], name, value)
            return
        super().__setattr__(name, value)

    @property
    def weight(self) -> nn.Parameter:
        return cast(nn.Parameter, self.linear.weight)

    @property
    def bias(self) -> Optional[nn.Parameter]:
        return cast(Optional[nn.Parameter], self.linear.bias)

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def _compute_smooth_scale(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.smooth_diag or x.numel() == 0:
            return None
        with torch.no_grad():
            x2d = x.detach().reshape(-1, x.shape[-1])
            if self._act_ema.device != x2d.device:
                self._act_ema = self._act_ema.to(device=x2d.device)
                self._ema_ready = self._ema_ready.to(device=x2d.device)
            # Keep EMA updates on-device to avoid per-layer host synchronization stalls.
            is_finite_t = torch.isfinite(x2d)
            is_finite_batch = is_finite_t.all()
            cur_absmax = torch.where(is_finite_t, x2d.abs(), torch.zeros_like(x2d)).amax(dim=0).to(torch.float32).clamp(min=1e-12)
            if self.training:
                next_ema = torch.where(
                    self._ema_ready,
                    self._act_ema * self.ema_decay + cur_absmax * (1.0 - self.ema_decay),
                    cur_absmax,
                )
                self._act_ema.copy_(torch.where(is_finite_batch, next_ema, self._act_ema))
                self._ema_ready.logical_or_(is_finite_batch)
            eff_act = torch.where(is_finite_batch, torch.maximum(self._act_ema, cur_absmax * 0.5), self._act_ema)
            w_absmax = self.linear.weight.detach().abs().amax(dim=0).to(torch.float32).clamp(min=1e-12)
            scale = torch.sqrt(eff_act / w_absmax).clamp(min=1e-4, max=1e4)
            return scale.to(device=x.device, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "fp16_e8m0":
            return _ScaleResilientLinearFP16Fn.apply(x, self.linear.weight, self.linear.bias)
        w_fmt, a_fmt, g_fmt = _mode_formats(self.mode)
        smooth_scale = self._compute_smooth_scale(x)
        return _ScaleResilientLinearFn.apply(
            x,
            self.linear.weight,
            self.linear.bias,
            smooth_scale,
            w_fmt,
            a_fmt,
            g_fmt,
            self.block_size,
            self.use_hadamard,
        )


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
                    x.shape,
                    w_q.to(torch.float32),
                    dy_q.to(torch.float32),
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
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
                    x_q.to(torch.float32),
                    weight.shape,
                    dy_q.to(torch.float32),
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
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


class ScaleResilientConv2d(nn.Module):
    """Experimental E8M0 precision wrapper for external nn.Conv2d modules."""

    def __init__(
        self,
        conv: nn.Conv2d,
        *,
        mode: PrecisionMode = "auto",
        block_size: int = 32,
        warn: bool = True,
    ) -> None:
        super().__init__()
        resolved_mode, _ = _resolve_precision_mode(mode, conv.weight.device)
        warn_experimental(
            "luminamoon.experimental.nn.ScaleResilientConv2d",
            f"Wrapping nn.Conv2d in mode={resolved_mode!r} (requested={mode!r}).",
            warn=warn,
            stacklevel=3,
        )
        self.conv = conv
        self.requested_mode: PrecisionMode = mode
        self.mode: ResolvedPrecisionMode = resolved_mode
        self.block_size = int(block_size)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("weight", "bias") and "conv" in self.__dict__.get("_modules", {}):
            setattr(self._modules["conv"], name, value)
            return
        super().__setattr__(name, value)

    @property
    def weight(self) -> nn.Parameter:
        return cast(nn.Parameter, self.conv.weight)

    @property
    def bias(self) -> Optional[nn.Parameter]:
        return cast(Optional[nn.Parameter], self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.mode == "fp16_e8m0"
            and x.ndim == 4
            and not isinstance(self.conv.padding, str)
            and self.conv.padding_mode == "zeros"
        ):
            return _ScaleResilientConv2dFP16Fn.apply(
                x,
                self.conv.weight,
                self.conv.bias,
                self.conv.stride,
                self.conv.padding,
                self.conv.dilation,
                self.conv.groups,
            )
        w_fmt, a_fmt, _ = _mode_formats(self.mode)
        orig_dtype = x.dtype
        # Straight-through E8M0 quantization preserves autograd across arbitrary Conv2d shapes.
        x32 = _SafeFP16CastFn.apply(x, torch.float32) if orig_dtype == torch.float16 else x.to(torch.float32)
        w32 = (
            _SafeFP16CastFn.apply(self.conv.weight, torch.float32)
            if self.conv.weight.dtype == torch.float16
            else self.conv.weight.to(torch.float32)
        )
        x_q = x32 + (quantize_e8m0_tensor(x32, a_fmt, block_size=self.block_size) - x32).detach()
        w_q = w32 + (quantize_e8m0_tensor(w32, w_fmt, block_size=self.block_size) - w32).detach()
        b32 = (
            (_SafeFP16CastFn.apply(self.conv.bias, torch.float32) if self.conv.bias.dtype == torch.float16 else self.conv.bias.to(torch.float32))
            if self.conv.bias is not None
            else None
        )
        out = self.conv._conv_forward(x_q, w_q, b32)
        return _SafeFP16CastFn.apply(out, orig_dtype) if orig_dtype == torch.float16 else out.to(orig_dtype)


def wrap_scale_resilient(
    module: nn.Module,
    *,
    mode: PrecisionMode = "auto",
    block_size: int = 32,
    use_hadamard: bool = True,
    smooth_diag: bool = True,
    wrap_conv2d: bool = True,
    device: Optional[torch.device | str] = None,
    warn: bool = True,
) -> nn.Module:
    """Recursively wrap ``nn.Linear`` (and optionally ``nn.Conv2d``) layers in-place.

    Uses ``type(child) is nn.Linear`` so internal subclasses such as
    ``NonDynamicallyQuantizableLinear`` (e.g. ``MultiheadAttention.out_proj``) remain intact.
    When ``mode="auto"``, selects the precision format from the module's device capabilities.
    """
    inferred_dev = _infer_module_device(module, device)
    resolved_mode, _ = _resolve_precision_mode(mode, inferred_dev)
    warn_experimental(
        "luminamoon.experimental.nn.wrap_scale_resilient",
        f"Wrapping module tree in mode={resolved_mode!r} (requested={mode!r}).",
        warn=warn,
        stacklevel=3,
    )
    for name, child in list(module.named_children()):
        if isinstance(child, (ScaleResilientLinear, ScaleResilientConv2d)):
            continue
        if type(child) is nn.Linear:
            setattr(
                module,
                name,
                ScaleResilientLinear(
                    child,
                    mode=resolved_mode,
                    block_size=block_size,
                    use_hadamard=use_hadamard,
                    smooth_diag=smooth_diag,
                    warn=False,
                ),
            )
        elif wrap_conv2d and type(child) is nn.Conv2d:
            setattr(
                module,
                name,
                ScaleResilientConv2d(child, mode=resolved_mode, block_size=block_size, warn=False),
            )
        else:
            wrap_scale_resilient(
                child,
                mode=resolved_mode,
                block_size=block_size,
                use_hadamard=use_hadamard,
                smooth_diag=smooth_diag,
                wrap_conv2d=wrap_conv2d,
                device=inferred_dev,
                warn=False,
            )
    return module


def unwrap_scale_resilient(module: nn.Module) -> nn.Module:
    """Restore wrapped ``ScaleResilientLinear`` and ``ScaleResilientConv2d`` layers in-place."""
    if isinstance(module, ScaleResilientLinear):
        return module.linear
    if isinstance(module, ScaleResilientConv2d):
        return module.conv
    for name, child in list(module.named_children()):
        if isinstance(child, ScaleResilientLinear):
            setattr(module, name, child.linear)
        elif isinstance(child, ScaleResilientConv2d):
            setattr(module, name, child.conv)
        else:
            unwrap_scale_resilient(child)
    return module


class PrecisionWrapper(nn.Module):
    """High-level wrapper for applying E8M0 low-bit or FP16-safe scaling to any nn.Module.

    Example::

        model = PrecisionWrapper(model)                    # auto-detect GPU capabilities
        model = PrecisionWrapper(model, mode="fp16_e8m0")  # FP16 without GradScaler
        raw_model = model.unwrap()                         # restore original layers
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        mode: PrecisionMode = "auto",
        block_size: int = 32,
        use_hadamard: bool = True,
        smooth_diag: bool = True,
        wrap_conv2d: bool = True,
        device: Optional[torch.device | str] = None,
        warn: bool = True,
    ) -> None:
        super().__init__()
        inferred_dev = _infer_module_device(module, device)
        resolved_mode, caps = _resolve_precision_mode(mode, inferred_dev)
        warn_experimental(
            "luminamoon.experimental.nn.PrecisionWrapper",
            f"Resolved mode={resolved_mode!r} on {caps.arch} (requested={mode!r}).",
            warn=warn,
            stacklevel=3,
        )
        self.requested_mode: PrecisionMode = mode
        self.resolved_mode: ResolvedPrecisionMode = resolved_mode
        self.capabilities: LowBitCapabilities = caps

        if type(module) is nn.Linear:
            self.module: nn.Module = ScaleResilientLinear(
                module,
                mode=resolved_mode,
                block_size=block_size,
                use_hadamard=use_hadamard,
                smooth_diag=smooth_diag,
                warn=False,
            )
        elif wrap_conv2d and type(module) is nn.Conv2d:
            self.module = ScaleResilientConv2d(
                module,
                mode=resolved_mode,
                block_size=block_size,
                warn=False,
            )
        else:
            wrap_scale_resilient(
                module,
                mode=resolved_mode,
                block_size=block_size,
                use_hadamard=use_hadamard,
                smooth_diag=smooth_diag,
                wrap_conv2d=wrap_conv2d,
                device=inferred_dev,
                warn=False,
            )
            self.module = module

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)

    def unwrap(self) -> nn.Module:
        """Restore and return the underlying module with original Linear/Conv2d layers."""
        return unwrap_scale_resilient(self.module)

    def extra_repr(self) -> str:
        return (
            f"requested_mode={self.requested_mode!r}, "
            f"resolved_mode={self.resolved_mode!r}, arch={self.capabilities.arch!r}"
        )


__all__ = [
    "PrecisionMode",
    "PrecisionWrapper",
    "ResolvedPrecisionMode",
    "ScaleResilientConv2d",
    "ScaleResilientLinear",
    "quantize_e8m0_tensor",
    "unwrap_scale_resilient",
    "wrap_scale_resilient",
]
