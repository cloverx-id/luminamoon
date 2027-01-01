"""Guard-free algebraic ONNX export helpers for Ra-family activations and RaNorm."""

from __future__ import annotations

import math
from typing import Any, Optional

from ._compat import torch

_SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)


def _to_work_fp32(x: Any) -> Any:
    return x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x


def _onnx_ra_tanh(x: Any, b: float) -> Any:
    x_w = _to_work_fp32(x)
    a = x_w.abs()
    ba = b * (b + a)
    return ((ba * x_w) / (ba + x_w * x_w)).to(x.dtype)


def _onnx_ra_gelu(x: Any) -> Any:
    x_w = _to_work_fp32(x)
    z = _SQRT_2_OVER_PI * x_w
    a = z.abs()
    return (0.5 * x_w * (1.0 + (z * (1.0 + a)) / (1.0 + a + a * a))).to(x.dtype)


def _onnx_pos_ra_gate(z: Any, b: float) -> Any:
    z_w = _to_work_fp32(z)
    a = z_w.abs()
    b2 = b * b
    return (0.5 * (1.0 + (z_w * (b + a)) / (b2 + b * a + a * a))).to(z.dtype)


def _onnx_ra_gated(gate: Any, up: Any, b: float, *, is_swiglu: bool) -> Any:
    z = _to_work_fp32(gate)
    u = _to_work_fp32(up)
    a = z.abs()
    b2 = b * b
    denom = b2 + b * a + a * a
    if is_swiglu:
        s = z * (0.5 * (1.0 + (z * (b + a)) / denom))
    else:
        s = (b * (b + a) * z) / denom
    return (s * u).to(gate.dtype)


def _onnx_ra_norm(
    x: Any, weight: Optional[Any], bias: Optional[Any], eps: float, dims: tuple[int, ...]
) -> Any:
    x_f32 = _to_work_fp32(x)
    mad = x_f32.abs().mean(dim=dims, keepdim=True)
    y = x_f32 / (mad + eps)
    if weight is not None:
        y = y * (weight.to(x_f32.dtype) if weight.dtype != x_f32.dtype else weight)
    if bias is not None:
        y = y + (bias.to(x_f32.dtype) if bias.dtype != x_f32.dtype else bias)
    return y.to(x.dtype) if x.dtype != y.dtype else y


def _onnx_ra_softmax(scores: Any, dim: int, scale: float) -> Any:
    s = _to_work_fp32(scores)
    max_s = s.max(dim=dim, keepdim=True)[0]
    u = (max_s - s) * scale
    q = (1.0 - u).clamp(min=0.0) / (1.0 + u)
    q2 = q * q
    q4 = q2 * q2
    phi = q4 * q4
    out = phi / phi.sum(dim=dim, keepdim=True).clamp(min=1e-38)
    return out.to(scores.dtype) if out.dtype != scores.dtype else out
