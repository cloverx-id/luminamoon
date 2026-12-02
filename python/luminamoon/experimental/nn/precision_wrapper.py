from __future__ import annotations

from typing import Any, Optional, Tuple, cast

import torch
import torch.nn as nn

from .._capabilities import LowBitCapabilities, detect_lowbit_capabilities
from .._warnings import warn_experimental
from ._precision_autograd import (
    PrecisionMode,
    ResolvedPrecisionMode,
    _VALID_MODES,
    _SafeFP16CastFn,
    _ScaleResilientConv2dFP16Fn,
    _ScaleResilientLinearFn,
    _ScaleResilientLinearFP16Fn,
    _combine_scales_mul as _combine_scales_mul,
    _mode_formats,
    _scale_tensor_to_fp16 as _scale_tensor_to_fp16,
    quantize_e8m0_tensor,
)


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
