"""Norm-free rational dynamic error-function module (`ra_erf`, `DynamicRaErf`)."""

from __future__ import annotations

import math
from typing import Any, Sequence, Union

from luminamoon.nn._compat import BaseModule, _HAS_NUMPY, _HAS_TORCH, _as_numpy, _is_torch_compiling, nn, np, torch
from luminamoon.nn._simd_ops import _cpu_dynamic_ra_erf_fwd, _cpu_ra_erf_fwd
from luminamoon.nn.dynamic_tanh import _safe_cast_torch, _validate_finite_float, _validate_shape

from .._warnings import warn_experimental
from ._dyn_erf_kernels import can_use_triton_dynamic_ra_erf, triton_dynamic_ra_erf
from ._exp_quant_kernels import triton_ra_erf

# Abramowitz & Stegun 7.1.27 rational erf coefficients (0 exp, 0 erf, 0 sqrt; max abs error < 5e-4).
_A1 = 0.278393
_A2 = 0.230389
_A3 = 0.000972
_A4 = 0.078108


def ra_erf(x: Any, *, warn: bool = False) -> Any:
    """Rational odd-symmetric approximation to ``erf(x)`` without ``exp``, ``erf``, or ``sqrt``.

    Preserves odd symmetry, ``C^1`` smoothness at zero (with autograd derivative ``4 * _A1``
    at ``x == 0``), and finite saturation to ``+/-1.0`` for large magnitudes without overflow.
    """
    if warn:
        warn_experimental("luminamoon.experimental.nn.ra_erf", stacklevel=3)

    if _HAS_TORCH and isinstance(x, torch.Tensor):
        if x.is_complex():
            raise TypeError(f"ra_erf does not support complex tensors, got dtype={x.dtype}.")
        if x.is_cuda and not _is_torch_compiling():
            fused = triton_ra_erf(x)
            if fused is not None:
                return fused
        cpu_out = _cpu_ra_erf_fwd(x)
        if cpu_out is not None:
            return cpu_out
        orig_dtype = x.dtype
        is_float = x.is_floating_point()
        work = x.to(torch.float32) if (not is_float or orig_dtype in (torch.float16, torch.bfloat16)) else x
        # Avoid torch.abs() at 0.0 where AbsBackward returns 0.0 instead of the C^1 slope 4 * _A1.
        az = torch.where(work >= 0.0, work, -work).clamp(max=256.0)
        poly = 1.0 + az * (_A1 + az * (_A2 + az * (_A3 + az * _A4)))
        inv_p2 = 1.0 / (poly * poly)
        mag = 1.0 - inv_p2 * inv_p2
        out = torch.where(work >= 0.0, mag, -mag)
        out = torch.where(work == work, out, work)
        return _safe_cast_torch(out, orig_dtype) if is_float else out

    if _HAS_NUMPY:
        raw = _as_numpy(x)
        arr = np.asarray(raw)
        if np.iscomplexobj(arr):
            raise TypeError(f"ra_erf does not support complex inputs, got dtype={arr.dtype}.")
        orig_dt = arr.dtype
        is_float = np.issubdtype(orig_dt, np.floating)
        work = arr.astype(np.float32, copy=False) if (not is_float or orig_dt == np.float16) else arr
        az = np.minimum(np.abs(work), 256.0)
        poly = 1.0 + az * (_A1 + az * (_A2 + az * (_A3 + az * _A4)))
        inv_p2 = 1.0 / (poly * poly)
        mag = 1.0 - inv_p2 * inv_p2
        out = np.where(work >= 0.0, mag, -mag)
        out = np.where(np.isnan(work), work, out)
        if orig_dt == np.float16:
            return np.clip(out, -65504.0, 65504.0).astype(np.float16, copy=False)
        return out.astype(orig_dt, copy=False) if is_float else out.astype(np.float32, copy=False)

    raise RuntimeError("ra_erf requires either PyTorch or NumPy.")


class DynamicRaErf(BaseModule):
    """Experimental norm-free dynamic rational erf layer (`weight * ra_erf(alpha * x + shift) + bias`).

    Mirrors the production ``DynamicRaTanh`` interface while using the ``ra_erf`` rational
    approximation (Derf adaptation without ``erf`` or ``exp``).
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
        elementwise_affine: bool = True,
        bias: bool = True,
        device: Any = None,
        dtype: Any = None,
        warn: bool = True,
    ) -> None:
        super().__init__()
        warn_experimental("luminamoon.experimental.nn.DynamicRaErf", warn=warn, stacklevel=3)
        self.normalized_shape = _validate_shape(normalized_shape)
        self.alpha_init = _validate_finite_float("alpha_init", alpha_init)
        self.shift_init = _validate_finite_float("shift_init", shift_init)
        self.learnable_shift = bool(learnable_shift)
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
            raise RuntimeError("DynamicRaErf requires either PyTorch or NumPy.")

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
        elif _HAS_NUMPY:
            self.alpha[...] = self.alpha_init
            if self.shift is not None:
                self.shift[...] = self.shift_init
            if self.weight is not None:
                self.weight[...] = 1.0
            if self.bias is not None:
                self.bias[...] = 0.0

    def extra_repr(self) -> str:
        return (
            f"{self.normalized_shape}, alpha_init={self.alpha_init}, shift_init={self.shift_init}, "
            f"learnable_shift={self.learnable_shift}, elementwise_affine={self.elementwise_affine}, "
            f"bias={self.use_bias}"
        )

    def forward(self, x: Any) -> Any:
        if _HAS_TORCH and isinstance(x, torch.Tensor):
            if x.is_complex():
                raise TypeError(f"DynamicRaErf does not support complex tensors, got dtype={x.dtype}.")
            if x.ndim < len(self.normalized_shape) or tuple(x.shape[-len(self.normalized_shape) :]) != self.normalized_shape:
                raise ValueError(
                    f"Expected trailing dimensions {self.normalized_shape}, got shape {tuple(x.shape)}."
                )
            if can_use_triton_dynamic_ra_erf(x, self.alpha, self.shift, self.weight, self.bias):
                return triton_dynamic_ra_erf(
                    x, self.alpha, self.shift, self.weight, self.bias,
                    math.prod(self.normalized_shape), compiling=_is_torch_compiling(),
                )
            cpu_out = _cpu_dynamic_ra_erf_fwd(
                x, self.alpha, self.shift, self.weight, self.bias, math.prod(self.normalized_shape),
            )
            if cpu_out is not None:
                return cpu_out
            orig_dtype = x.dtype
            is_float = x.is_floating_point()
            work_dtype = torch.float32 if (not is_float or orig_dtype in (torch.float16, torch.bfloat16)) else orig_dtype
            z = x.to(work_dtype) * self.alpha.to(device=x.device, dtype=work_dtype)
            if self.shift is not None:
                z = z + self.shift.to(device=x.device, dtype=work_dtype)
            y = ra_erf(z, warn=False)
            if self.weight is not None:
                y = y * self.weight.to(device=x.device, dtype=work_dtype)
            if self.bias is not None:
                y = y + self.bias.to(device=x.device, dtype=work_dtype)
            return _safe_cast_torch(y, orig_dtype) if is_float else y

        if _HAS_NUMPY:
            arr = np.asarray(_as_numpy(x))
            if np.iscomplexobj(arr):
                raise TypeError(f"DynamicRaErf does not support complex inputs, got dtype={arr.dtype}.")
            if arr.ndim < len(self.normalized_shape) or tuple(arr.shape[-len(self.normalized_shape) :]) != self.normalized_shape:
                raise ValueError(
                    f"Expected trailing dimensions {self.normalized_shape}, got shape {tuple(arr.shape)}."
                )
            orig_dt = arr.dtype
            is_float = np.issubdtype(orig_dt, np.floating)
            work_dt = np.float64 if orig_dt == np.float64 else np.float32
            alpha_np = np.asarray(_as_numpy(self.alpha), dtype=work_dt)
            z = arr.astype(work_dt, copy=False) * alpha_np
            if self.shift is not None:
                z = z + np.asarray(_as_numpy(self.shift), dtype=work_dt)
            y = ra_erf(z, warn=False)
            if self.weight is not None:
                y = y * np.asarray(_as_numpy(self.weight), dtype=work_dt)
            if self.bias is not None:
                y = y + np.asarray(_as_numpy(self.bias), dtype=work_dt)
            if orig_dt == np.float16:
                return np.clip(y, -65504.0, 65504.0).astype(np.float16, copy=False)
            return y.astype(orig_dt, copy=False) if is_float else y.astype(np.float32, copy=False)

        raise RuntimeError("DynamicRaErf requires either PyTorch or NumPy.")


__all__ = ["DynamicRaErf", "ra_erf"]
