"""Internal eager math and direct trigonometric helpers for QRoPE."""

from __future__ import annotations

import math
from typing import Any

from ._compat import _HAS_TRITON, _is_torch_compiling, torch

_INV_SQRT3: float = 1.0 / math.sqrt(3.0)
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_DEFAULT_QROPE_CACHE_CAP: int = 65536


def _compute_qrope_trig_direct(
    pos: Any,
    num_quaternions: int,
    base: float,
    freq_ratio: float,
    out_dtype: Any,
) -> tuple[Any, Any, Any, Any]:
    """Compute QRoPE trig tables on the fly without mutating cached buffers.

    Uses float64 frequency and phase accumulation on devices that support it so
    both float64 inputs and large sequence offsets (>= 2**24) remain accurate.
    """
    device = pos.device
    calc_dtype = torch.float32 if device.type == "mps" else torch.float64
    q_idx = torch.arange(0, num_quaternions, device=device, dtype=calc_dtype)
    theta_l = 1.0 / (base ** (q_idx / float(num_quaternions)))
    theta_r = theta_l * float(freq_ratio)
    pos_f = pos.to(dtype=calc_dtype).unsqueeze(-1)
    half_l = pos_f * (theta_l * 0.5)
    half_r = pos_f * (theta_r * 0.5)
    cos_l = torch.cos(half_l).to(dtype=out_dtype)
    sin_l = (torch.sin(half_l) * _INV_SQRT3).to(dtype=out_dtype)
    cos_r = torch.cos(half_r).to(dtype=out_dtype)
    sin_r = (torch.sin(half_r) * _INV_SQRT2).to(dtype=out_dtype)
    return cos_l, sin_l, cos_r, sin_r


def _compute_qrope_2d_trig(
    y_coords: Any,
    x_coords: Any,
    num_quaternions: int,
    base: float,
    freq_ratio: float,
    out_dtype: Any,
) -> tuple[Any, Any, Any, Any]:
    """Compute 2D QRoPE trig tables mapping `y` to left rotation and `x` to right rotation."""
    device = y_coords.device
    calc_dtype = torch.float32 if device.type == "mps" else torch.float64
    q_idx = torch.arange(0, num_quaternions, device=device, dtype=calc_dtype)
    theta_y = 1.0 / (base ** (q_idx / float(num_quaternions)))
    theta_x = theta_y * float(freq_ratio)
    half_y = y_coords.to(dtype=calc_dtype).unsqueeze(-1) * (theta_y * 0.5)
    half_x = x_coords.to(dtype=calc_dtype).unsqueeze(-1) * (theta_x * 0.5)
    cos_l = torch.cos(half_y).to(dtype=out_dtype)
    sin_l = (torch.sin(half_y) * _INV_SQRT3).to(dtype=out_dtype)
    cos_r = torch.cos(half_x).to(dtype=out_dtype)
    sin_r = (torch.sin(half_x) * _INV_SQRT2).to(dtype=out_dtype)
    return cos_l, sin_l, cos_r, sin_r


def _qrope_eager(x: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any, sign: float = 1.0) -> Any:
    batch, heads, seq_len, d_head = x.shape
    num_quaternions, input_dtype = d_head // 4, x.dtype
    compute_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
    w, i, j, k = x.to(compute_dtype).reshape(batch, heads, seq_len, num_quaternions, 4).unbind(dim=-1)
    t_b = 1 if cos_l.numel() == seq_len * num_quaternions else batch
    cl = cos_l.to(compute_dtype).reshape(t_b, 1, seq_len, num_quaternions)
    sl = sin_l.to(compute_dtype).reshape(t_b, 1, seq_len, num_quaternions)
    cr = cos_r.to(compute_dtype).reshape(t_b, 1, seq_len, num_quaternions)
    sr = sin_r.to(compute_dtype).reshape(t_b, 1, seq_len, num_quaternions)
    if sign <= 0:
        sl, sr = -sl, -sr

    yw = cl * w - sl * (i + j + k)
    yi = cl * i + sl * (w + k - j)
    yj = cl * j + sl * (w + i - k)
    yk = cl * k + sl * (w + j - i)

    ow = cr * yw - sr * (yi - yj)
    oi = cr * yi + sr * (yw + yk)
    oj = cr * yj + sr * (yk - yw)
    ok = cr * yk - sr * (yi + yj)
    return torch.stack((ow, oi, oj, ok), dim=-1).reshape(batch, heads, seq_len, d_head).to(dtype=input_dtype)


def _can_triton_qrope(x: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any, fn: Any) -> bool:
    return bool(
        _HAS_TRITON and fn is not None and x.is_cuda and not _is_torch_compiling()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and cos_l.device == x.device and sin_l.device == x.device
        and cos_r.device == x.device and sin_r.device == x.device
    )
