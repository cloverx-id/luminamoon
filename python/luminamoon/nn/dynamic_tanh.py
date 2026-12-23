"""Norm-free rational dynamic activation module (`DynamicRaTanh`)."""

from __future__ import annotations

import math
from typing import Any, Sequence, Tuple, Union

from ._compat import BaseModule, _HAS_NUMPY, _HAS_TORCH, _as_numpy, _is_torch_compiling, nn, np, torch
from ._simd_ops import _cpu_dynamic_ra_tanh_fwd
from .activation import _validate_positive_b, ra_tanh
from .kernels._dyn_act import can_use_triton_dynamic_ra_tanh, triton_dynamic_ra_tanh


def _validate_shape(normalized_shape: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    if isinstance(normalized_shape, bool):
        raise ValueError(f"normalized_shape must contain positive integers, got {normalized_shape!r}.")
    if isinstance(normalized_shape, int):
        shape: Tuple[int, ...] = (normalized_shape,)
    else:
        dims = list(normalized_shape)
        if any(isinstance(s, bool) or not isinstance(s, int) for s in dims):
            raise ValueError(f"normalized_shape must contain positive integers, got {normalized_shape!r}.")
        shape = tuple(dims)
    if not shape or any(s <= 0 for s in shape):
        raise ValueError(f"normalized_shape must contain positive integers, got {normalized_shape!r}.")
    return shape


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite float, got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def _safe_cast_torch(t: Any, dt: Any) -> Any:
    if dt == torch.float16:
        return t.clamp(-65504.0, 65504.0).to(dt)
    return t.to(dt) if t.dtype != dt else t


class DynamicRaTanh(BaseModule):
    """Norm-free dynamic rational tanh layer (`weight * RaTanh(alpha * x + shift, b) + bias`).

    Combines a learnable scalar input scale `alpha`, an optional learnable scalar
    pre-activation `shift`, `RaTanh` rational saturation (without `exp`/`tanh` calls),
    and optional elementwise affine parameters (`weight`, `bias`).
    """

    alpha: Any
    shift: Any
    weight: Any
    bias: Any

    def __init__(
        self,
        normalized_shape: Union[int, Sequence[int]],
        *,
        alpha_init: float = 0.5,
        shift_init: float = 0.0,
        learnable_shift: bool = True,
        b: float = 1.0,
        elementwise_affine: bool = True,
        bias: bool = True,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.normalized_shape = _validate_shape(normalized_shape)
        self.alpha_init = _validate_finite_float("alpha_init", alpha_init)
        self.shift_init = _validate_finite_float("shift_init", shift_init)
        self.learnable_shift = bool(learnable_shift)
        self.b = _validate_positive_b(b)
        self.elementwise_affine = bool(elementwise_affine)
        self.use_bias = bool(bias) and self.elementwise_affine

        if _HAS_TORCH:
            self.alpha = nn.Parameter(torch.full((1,), self.alpha_init, device=device, dtype=dtype))
            self.register_parameter(
                "shift",
                nn.Parameter(torch.full((1,), self.shift_init, device=device, dtype=dtype))
                if self.learnable_shift
                else None,
            )
            if self.elementwise_affine:
                self.weight = nn.Parameter(torch.ones(self.normalized_shape, device=device, dtype=dtype))
                self.register_parameter(
                    "bias",
                    nn.Parameter(torch.zeros(self.normalized_shape, device=device, dtype=dtype))
                    if self.use_bias
                    else None,
                )
            else:
                self.register_parameter("weight", None)
                self.register_parameter("bias", None)
        elif _HAS_NUMPY:
            self.alpha = np.full((1,), self.alpha_init, dtype=np.float32)
            self.shift = np.full((1,), self.shift_init, dtype=np.float32) if self.learnable_shift else None
            if self.elementwise_affine:
                self.weight = np.ones(self.normalized_shape, dtype=np.float32)
                self.bias = np.zeros(self.normalized_shape, dtype=np.float32) if self.use_bias else None
            else:
                self.weight = None
                self.bias = None
        else:
            raise ImportError("DynamicRaTanh requires either PyTorch or NumPy.")

    def reset_parameters(self) -> None:
        if _HAS_TORCH and isinstance(self.alpha, torch.Tensor):
            with torch.no_grad():
                self.alpha.fill_(self.alpha_init)
                if self.shift is not None:
                    self.shift.fill_(self.shift_init)
                if self.weight is not None:
                    self.weight.fill_(1.0)
                if self.bias is not None:
                    self.bias.zero_()
            return
        if _HAS_NUMPY and isinstance(self.alpha, np.ndarray):
            self.alpha.fill(self.alpha_init)
            if self.shift is not None:
                self.shift.fill(self.shift_init)
            if self.weight is not None:
                self.weight.fill(1.0)
            if self.bias is not None:
                self.bias.fill(0.0)

    def forward(self, x: Any) -> Any:
        n_dims = len(self.normalized_shape)
        if _HAS_TORCH and isinstance(x, torch.Tensor):
            if x.ndim < n_dims or tuple(x.shape[-n_dims:]) != self.normalized_shape:
                raise ValueError(f"Expected input trailing shape {self.normalized_shape}, got {tuple(x.shape)}.")
            if x.is_complex():
                raise ValueError(f"DynamicRaTanh does not support complex input dtype {x.dtype}.")
            if can_use_triton_dynamic_ra_tanh(x, self.alpha, self.shift, self.weight, self.bias):
                return triton_dynamic_ra_tanh(
                    x, self.alpha, self.shift, self.weight, self.bias,
                    math.prod(self.normalized_shape), self.b, compiling=_is_torch_compiling(),
                )
            cpu_out = _cpu_dynamic_ra_tanh_fwd(
                x, self.alpha, self.shift, self.weight, self.bias, math.prod(self.normalized_shape), self.b,
            )
            if cpu_out is not None:
                return cpu_out
            is_float_in = x.is_floating_point()
            work_dtype = torch.float32 if (not is_float_in or x.dtype in (torch.float16, torch.bfloat16)) else x.dtype
            x_w = x.to(work_dtype) if x.dtype != work_dtype else x
            alpha_w = self.alpha.to(work_dtype) if self.alpha.dtype != work_dtype else self.alpha
            z = x_w * alpha_w
            if self.shift is not None:
                shift_w = self.shift.to(work_dtype) if self.shift.dtype != work_dtype else self.shift
                z = z + shift_w
            y = ra_tanh(z, b=self.b)
            if self.weight is not None:
                weight_w = self.weight.to(work_dtype) if self.weight.dtype != work_dtype else self.weight
                y = y * weight_w
            if self.bias is not None:
                bias_w = self.bias.to(work_dtype) if self.bias.dtype != work_dtype else self.bias
                y = y + bias_w
            return _safe_cast_torch(y, x.dtype) if is_float_in else y

        if _HAS_NUMPY and isinstance(x, np.ndarray):
            if x.ndim < n_dims or tuple(x.shape[-n_dims:]) != self.normalized_shape:
                raise ValueError(f"Expected input trailing shape {self.normalized_shape}, got {tuple(x.shape)}.")
            out_dtype = x.dtype
            work_dtype_np = np.float64 if out_dtype == np.float64 else np.float32
            x_w = np.asarray(x, dtype=work_dtype_np)
            alpha_np = np.asarray(_as_numpy(self.alpha), dtype=work_dtype_np)
            z_np = x_w * alpha_np
            if self.shift is not None:
                shift_np = np.asarray(_as_numpy(self.shift), dtype=work_dtype_np)
                z_np = z_np + shift_np
            y_np = np.asarray(ra_tanh(z_np, b=self.b), dtype=work_dtype_np)
            if self.weight is not None:
                weight_np = np.asarray(_as_numpy(self.weight), dtype=work_dtype_np)
                y_np = y_np * weight_np
            if self.bias is not None:
                bias_np = np.asarray(_as_numpy(self.bias), dtype=work_dtype_np)
                y_np = y_np + bias_np
            if out_dtype == np.float16:
                y_np = np.clip(y_np, -65504.0, 65504.0)
            return y_np.astype(out_dtype, copy=False) if np.issubdtype(out_dtype, np.floating) else y_np

        raise TypeError(f"Unsupported input type {type(x)} for DynamicRaTanh. Expected torch.Tensor or np.ndarray.")

    def extra_repr(self) -> str:
        return (
            f"{self.normalized_shape}, alpha_init={self.alpha_init}, "
            f"learnable_shift={self.learnable_shift}, b={self.b}, "
            f"elementwise_affine={self.elementwise_affine}, bias={self.use_bias}"
        )


__all__ = ["DynamicRaTanh"]
