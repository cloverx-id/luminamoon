from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._warnings import warn_experimental
from .hadamard import hadamard_transform

PrecisionMode = Literal["w8a8g8", "w4a8g8", "w4a4g8", "w4a4g4", "fp16_e8m0"]
_VALID_MODES = frozenset({"w8a8g8", "w4a8g8", "w4a4g8", "w4a4g4", "fp16_e8m0"})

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
_GRID_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}


def _get_grid(kind: str, device: torch.device) -> torch.Tensor:
    key = (kind, str(device))
    g = _GRID_CACHE.get(key)
    if g is None:
        g = torch.tensor(_FP8_POS_LIST if kind == "fp8" else _FP4_POS_LIST, dtype=torch.float32, device=device)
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

    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    if fmt == "fp16":
        # Keep block peak near 1.0 in FP16 so both 1e-20 and 1e+20 avoid overflow/underflow.
        safe_max = torch.clamp(max_abs, min=1e-38)
        exp = torch.ceil(torch.log2(safe_max)).clamp(-126.0, 127.0)
        scale = torch.where(max_abs > 0.0, torch.pow(2.0, exp), torch.ones_like(max_abs))
        q_scaled = (blocks / scale).to(torch.float16).to(torch.float32)
        return (q_scaled * scale).reshape(-1)[:numel].reshape(orig_shape)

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

    return (sgn * q_mag * scale).reshape(-1)[:numel].reshape(orig_shape)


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

        b32 = bias.to(torch.float32) if bias is not None else None
        out = F.linear(x_q, w_q, b32)

        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.w_fmt = w_fmt
        ctx.a_fmt = a_fmt
        ctx.g_fmt = g_fmt
        ctx.block_size = block_size
        ctx.use_smooth_bwd = smooth_scale is not None
        ctx.orig_dtype = orig_dtype
        return out.to(orig_dtype)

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

        if ctx.use_smooth_bwd:
            # Decoupled exact per-column normalization prevents a single outlier channel from
            # crushing the remaining channels in the E8M0 block without trading off X vs W range.
            x_2d_raw = x32.reshape(-1, x32.shape[-1])
            sx_raw = x_2d_raw.abs().amax(dim=0)
            sx = torch.where(sx_raw > 0.0, sx_raw, torch.ones_like(sx_raw))
            sw_raw = w32.abs().amax(dim=0)
            sw = torch.where(sw_raw > 0.0, sw_raw, torch.ones_like(sw_raw))

            w_q = quantize_e8m0_tensor(w32 / sw, ctx.w_fmt, block_size=ctx.block_size, stochastic=False)
            x_q_2d = quantize_e8m0_tensor(x_2d_raw / sx, ctx.a_fmt, block_size=ctx.block_size, stochastic=False)

            grad_x = (torch.matmul(dy32, w_q) * sw).to(x.dtype)
            dy_2d = dy32.reshape(-1, dy32.shape[-1])
            grad_w = (torch.matmul(dy_2d.transpose(0, 1), x_q_2d) * sx).to(weight.dtype)
        else:
            w_q = quantize_e8m0_tensor(w32, ctx.w_fmt, block_size=ctx.block_size, stochastic=False)
            x_q = quantize_e8m0_tensor(x32, ctx.a_fmt, block_size=ctx.block_size, stochastic=False)
            grad_x = torch.matmul(dy32, w_q).to(x.dtype)
            dy_2d = dy32.reshape(-1, dy32.shape[-1])
            x_2d = x_q.reshape(-1, x_q.shape[-1])
            grad_w = torch.matmul(dy_2d.transpose(0, 1), x_2d).to(weight.dtype)

        grad_b = dy_2d.sum(dim=0).to(ctx.orig_dtype) if ctx.has_bias else None

        return grad_x, grad_w, grad_b, None, None, None, None, None, None


class ScaleResilientLinear(nn.Module):
    """Experimental E8M0 precision wrapper for external nn.Linear modules.

    Supports mixed precision (default ``"w4a8g8"``) with optional Online EMA SmoothDiag
    and H_16 rotation while exposing ``.weight`` and ``.bias`` directly.
    """

    def __init__(
        self,
        linear: nn.Linear,
        *,
        mode: PrecisionMode = "w4a8g8",
        block_size: int = 32,
        use_hadamard: bool = True,
        smooth_diag: bool = True,
        ema_decay: float = 0.95,
        warn: bool = True,
    ) -> None:
        super().__init__()
        warn_experimental(
            "luminamoon.experimental.nn.ScaleResilientLinear",
            f"Wrapping nn.Linear in mode={mode!r}.",
            warn=warn,
            stacklevel=3,
        )
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported mode={mode!r}; expected one of {sorted(_VALID_MODES)}.")
        self.linear = linear
        self.mode: PrecisionMode = mode
        self.block_size = int(block_size)
        self.use_hadamard = bool(use_hadamard)
        self.smooth_diag = bool(smooth_diag)
        self.ema_decay = float(ema_decay)

        in_features = int(linear.in_features)
        self.register_buffer("_act_ema", torch.ones(in_features, dtype=torch.float32))
        self.register_buffer("_ema_ready", torch.tensor(False, dtype=torch.bool))

    @property
    def weight(self) -> nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> Optional[nn.Parameter]:
        return self.linear.bias

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def _compute_smooth_scale(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.smooth_diag:
            return None
        with torch.no_grad():
            x2d = x.detach().to(torch.float32).reshape(-1, x.shape[-1])
            cur_absmax = x2d.abs().amax(dim=0).clamp(min=1e-12)
            if self.training:
                if not bool(self._ema_ready.item()):
                    self._act_ema.copy_(cur_absmax)
                    self._ema_ready.fill_(True)
                else:
                    self._act_ema.mul_(self.ema_decay).add_(cur_absmax, alpha=1.0 - self.ema_decay)
            # Blend slow EMA with bounded instantaneous peak so 1-step transient spikes
            # are mitigated immediately without polluting subsequent steps.
            eff_act = torch.maximum(self._act_ema, cur_absmax * 0.5)
            w_absmax = self.linear.weight.detach().to(torch.float32).abs().amax(dim=0).clamp(min=1e-12)
            scale = torch.sqrt(eff_act / w_absmax).clamp(min=1e-4, max=1e4)
            return scale.to(device=x.device, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


class ScaleResilientConv2d(nn.Module):
    """Experimental E8M0 precision wrapper for external nn.Conv2d modules."""

    def __init__(
        self,
        conv: nn.Conv2d,
        *,
        mode: PrecisionMode = "w4a8g8",
        block_size: int = 32,
        warn: bool = True,
    ) -> None:
        super().__init__()
        warn_experimental(
            "luminamoon.experimental.nn.ScaleResilientConv2d",
            f"Wrapping nn.Conv2d in mode={mode!r}.",
            warn=warn,
            stacklevel=3,
        )
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported mode={mode!r}; expected one of {sorted(_VALID_MODES)}.")
        self.conv = conv
        self.mode: PrecisionMode = mode
        self.block_size = int(block_size)

    @property
    def weight(self) -> nn.Parameter:
        return self.conv.weight

    @property
    def bias(self) -> Optional[nn.Parameter]:
        return self.conv.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_fmt, a_fmt, _ = _mode_formats(self.mode)
        orig_dtype = x.dtype
        # Straight-through E8M0 quantization preserves autograd across arbitrary Conv2d shapes.
        x32 = x.to(torch.float32)
        w32 = self.conv.weight.to(torch.float32)
        x_q = x32 + (quantize_e8m0_tensor(x32, a_fmt, block_size=self.block_size) - x32).detach()
        w_q = w32 + (quantize_e8m0_tensor(w32, w_fmt, block_size=self.block_size) - w32).detach()
        b32 = self.conv.bias.to(torch.float32) if self.conv.bias is not None else None
        out = F.conv2d(
            x_q,
            w_q,
            b32,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return out.to(orig_dtype)


def wrap_scale_resilient(
    module: nn.Module,
    *,
    mode: PrecisionMode = "w4a8g8",
    block_size: int = 32,
    use_hadamard: bool = True,
    smooth_diag: bool = True,
    wrap_conv2d: bool = True,
    warn: bool = True,
) -> nn.Module:
    """Recursively wrap exact ``nn.Linear`` (and optionally ``nn.Conv2d``) layers in-place.

    Uses ``type(child) is nn.Linear`` so internal subclasses such as
    ``NonDynamicallyQuantizableLinear`` (e.g. ``MultiheadAttention.out_proj``) remain intact.
    """
    warn_experimental(
        "luminamoon.experimental.nn.wrap_scale_resilient",
        f"Wrapping module tree in mode={mode!r}.",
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
                    mode=mode,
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
                ScaleResilientConv2d(child, mode=mode, block_size=block_size, warn=False),
            )
        else:
            wrap_scale_resilient(
                child,
                mode=mode,
                block_size=block_size,
                use_hadamard=use_hadamard,
                smooth_diag=smooth_diag,
                wrap_conv2d=wrap_conv2d,
                warn=False,
            )
    return module


__all__ = [
    "PrecisionMode",
    "ScaleResilientConv2d",
    "ScaleResilientLinear",
    "quantize_e8m0_tensor",
    "wrap_scale_resilient",
]
