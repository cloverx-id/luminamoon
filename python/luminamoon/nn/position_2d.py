"""2D Spin(4) double-quaternion rotary positional embedding (`QRoPE2D`)."""

from __future__ import annotations

from collections import OrderedDict
import math
import threading
from typing import Any, Optional

from ._compat import BaseModule, _HAS_TORCH, _HAS_TRITON, _is_onnx_export, _is_torch_compiling, torch
from ._custom_ops import _HAS_CUSTOM_OP, compiled_qrope_qk
from ._position_ops import _compute_qrope_2d_trig
from .kernels.position import triton_qrope_qk_forward
from .position import _QRoPEQKFunction, qrope

_QROPE2D_CACHE_MAX_ENTRIES = 64
_QROPE2D_CACHE_MAX_BYTES = 32 * 1024 * 1024


def _trig_nbytes(trig: tuple[Any, Any, Any, Any]) -> int:
    return sum(t.numel() * t.element_size() for t in trig)


def _resolve_2d_coords(
    seq_len: int,
    batch_size: int,
    device: Any,
    grid_hw: Optional[tuple[int, int]],
    y_coords: Optional[Any],
    x_coords: Optional[Any],
    stride: float,
) -> tuple[Any, Any]:
    if grid_hw is not None:
        if y_coords is not None or x_coords is not None:
            raise ValueError("Pass either grid_hw or (y_coords, x_coords), not both.")
        if len(grid_hw) != 2:
            raise ValueError(f"grid_hw must be a (H, W) tuple, got {grid_hw!r}.")
        h, w = int(grid_hw[0]), int(grid_hw[1])
        if h <= 0 or w <= 0 or h * w != seq_len:
            raise ValueError(f"grid_hw=({h}, {w}) must satisfy H > 0, W > 0, and H * W == seq_len ({seq_len}).")
        if not math.isfinite(stride) or stride <= 0.0:
            raise ValueError(f"stride must be finite and > 0, got {stride!r}.")
        coord_dtype = torch.float32 if device.type == "mps" else torch.float64
        ys = torch.arange(h, device=device, dtype=coord_dtype) * float(stride)
        xs = torch.arange(w, device=device, dtype=coord_dtype) * float(stride)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        return gy.reshape(-1), gx.reshape(-1)

    if y_coords is None or x_coords is None:
        raise ValueError("QRoPE2D requires either grid_hw=(H, W) or both y_coords and x_coords.")
    if not isinstance(y_coords, torch.Tensor) or not isinstance(x_coords, torch.Tensor):
        raise TypeError("y_coords and x_coords must be torch.Tensor instances.")
    if (
        y_coords.dtype == torch.bool
        or x_coords.dtype == torch.bool
        or y_coords.is_complex()
        or x_coords.is_complex()
    ):
        raise TypeError("y_coords and x_coords must have real numeric dtypes.")
    if y_coords.shape != x_coords.shape:
        raise ValueError(f"y_coords and x_coords must share shape, got {tuple(y_coords.shape)} and {tuple(x_coords.shape)}.")
    if y_coords.ndim == 1 and y_coords.shape[0] == seq_len:
        return y_coords.to(device=device), x_coords.to(device=device)
    if y_coords.ndim == 2 and y_coords.shape[1] == seq_len and y_coords.shape[0] in (1, batch_size):
        yc = y_coords.squeeze(0) if y_coords.shape[0] == 1 else y_coords
        xc = x_coords.squeeze(0) if x_coords.shape[0] == 1 else x_coords
        return yc.to(device=device), xc.to(device=device)
    raise ValueError(
        f"y_coords and x_coords must have shape ({seq_len},) or ({batch_size}, {seq_len}), got {tuple(y_coords.shape)}."
    )


class QRoPE2D(BaseModule):
    """2D Spin(4) double-quaternion rotary positional embedding.

    Encodes vertical coordinates `y` in the left unit-quaternion rotation `q_L(y)`
    and horizontal coordinates `x` in the right unit-quaternion rotation `q_R(x)`.
    Reuses the fused `qrope` Triton GPU, `torch.compile`, and Rust CPU SIMD kernels.
    """

    def __init__(
        self,
        head_dim: int = 32,
        base: float = 10000.0,
        freq_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("QRoPE2D requires PyTorch.")
        if head_dim <= 0 or head_dim % 4 != 0:
            raise ValueError(f"QRoPE2D requires head_dim > 0 divisible by 4, got {head_dim}.")
        if not math.isfinite(base) or base <= 1.0:
            raise ValueError(f"QRoPE2D requires finite base > 1.0, got {base!r}.")
        if not math.isfinite(freq_ratio) or freq_ratio <= 0.0:
            raise ValueError(f"QRoPE2D requires finite freq_ratio > 0.0, got {freq_ratio!r}.")
        self.head_dim = int(head_dim)
        self.num_quaternions = self.head_dim // 4
        self.base = float(base)
        self.freq_ratio = float(freq_ratio)
        self._cache_lock = threading.Lock()
        self._trig_cache: OrderedDict[tuple[int, int, float, str, Any], tuple[Any, Any, Any, Any]] = OrderedDict()
        self._trig_cache_bytes = 0

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for key in ("_cache_lock", "_trig_cache", "_trig_cache_bytes"):
            state.pop(key, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache_lock = threading.Lock()
        self._trig_cache = OrderedDict()
        self._trig_cache_bytes = 0

    def _compute_trig(
        self,
        seq_len: int,
        batch_size: int,
        device: Any,
        x_dtype: Any,
        grid_hw: Optional[tuple[int, int]],
        y_coords: Optional[Any],
        x_coords: Optional[Any],
        stride: float,
    ) -> tuple[Any, Any, Any, Any]:
        out_dtype = torch.float64 if x_dtype == torch.float64 else torch.float32
        if (
            grid_hw is not None
            and y_coords is None
            and x_coords is None
            and len(grid_hw) == 2
            and device.type != "meta"
            and not _is_torch_compiling()
            and not _is_onnx_export()
        ):
            h, w = int(grid_hw[0]), int(grid_hw[1])
            s_val = float(stride)
            if h > 0 and w > 0 and h * w == seq_len and math.isfinite(s_val) and s_val > 0.0:
                key = (h, w, s_val, str(device), out_dtype)
                with self._cache_lock:
                    cached = self._trig_cache.get(key)
                    if cached is not None:
                        self._trig_cache.move_to_end(key)
                        return cached
                # Exit inference_mode so cached tensors remain usable by subsequent autograd backward passes.
                with torch.inference_mode(False), torch.no_grad():
                    yc, xc = _resolve_2d_coords(seq_len, batch_size, device, grid_hw, None, None, s_val)
                    trig = _compute_qrope_2d_trig(yc, xc, self.num_quaternions, self.base, self.freq_ratio, out_dtype)
                entry_bytes = _trig_nbytes(trig)
                if entry_bytes <= _QROPE2D_CACHE_MAX_BYTES:
                    with self._cache_lock:
                        prev = self._trig_cache.pop(key, None)
                        if prev is not None:
                            self._trig_cache_bytes -= _trig_nbytes(prev)
                        self._trig_cache[key] = trig
                        self._trig_cache_bytes += entry_bytes
                        while (
                            len(self._trig_cache) > _QROPE2D_CACHE_MAX_ENTRIES
                            or self._trig_cache_bytes > _QROPE2D_CACHE_MAX_BYTES
                        ):
                            _, evicted = self._trig_cache.popitem(last=False)
                            self._trig_cache_bytes -= _trig_nbytes(evicted)
                return trig
        yc, xc = _resolve_2d_coords(seq_len, batch_size, device, grid_hw, y_coords, x_coords, stride)
        return _compute_qrope_2d_trig(yc, xc, self.num_quaternions, self.base, self.freq_ratio, out_dtype)

    def forward(
        self,
        x: Any,
        grid_hw: Optional[tuple[int, int]] = None,
        *,
        y_coords: Optional[Any] = None,
        x_coords: Optional[Any] = None,
        stride: float = 1.0,
    ) -> Any:
        if x.ndim != 4 or x.shape[-1] != self.head_dim:
            raise ValueError(f"QRoPE2D expected (B, H, S, {self.head_dim}), got {tuple(x.shape)}.")
        cl, sl, cr, sr = self._compute_trig(
            x.shape[2], x.shape[0], x.device, x.dtype, grid_hw, y_coords, x_coords, stride
        )
        return qrope(x, cl, sl, cr, sr)

    def apply_qk(
        self,
        q: Any,
        k: Any,
        grid_hw: Optional[tuple[int, int]] = None,
        *,
        y_coords: Optional[Any] = None,
        x_coords: Optional[Any] = None,
        stride: float = 1.0,
    ) -> tuple[Any, Any]:
        """Apply 2D QRoPE to a `(q, k)` pair with shared `(H, W)` grid or per-batch coordinates."""
        if q.ndim != 4 or q.shape[-1] != self.head_dim or k.ndim != 4 or k.shape[-1] != self.head_dim:
            raise ValueError(
                f"QRoPE2D expected (B, H, S, {self.head_dim}), got {tuple(q.shape)} and {tuple(k.shape)}."
            )
        if q.shape[2] != k.shape[2] or q.device != k.device:
            raise ValueError("apply_qk requires q and k to share seq_len and device.")
        if (
            isinstance(y_coords, torch.Tensor)
            and y_coords.ndim == 2
            and y_coords.shape[0] > 1
            and q.shape[0] != k.shape[0]
        ):
            raise ValueError("apply_qk requires q and k to share batch size for 2D per-batch coordinates.")
        trig_dtype = torch.float64 if (q.dtype == torch.float64 or k.dtype == torch.float64) else q.dtype
        cl, sl, cr, sr = self._compute_trig(
            q.shape[2], q.shape[0], q.device, trig_dtype, grid_hw, y_coords, x_coords, stride
        )
        if (
            _HAS_TRITON
            and not _is_onnx_export()
            and q.is_cuda
            and k.is_cuda
            and q.shape[0] == k.shape[0]
            and q.dtype == k.dtype
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and cl.device == q.device
        ):
            if _is_torch_compiling() and _HAS_CUSTOM_OP:
                return compiled_qrope_qk(q, k, cl, sl, cr, sr)
            if _QRoPEQKFunction is not None and not _is_torch_compiling():
                if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
                    return _QRoPEQKFunction.apply(q, k, cl, sl, cr, sr)
                return triton_qrope_qk_forward(q, k, cl, sl, cr, sr)
        return qrope(q, cl, sl, cr, sr), qrope(k, cl, sl, cr, sr)

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, base={self.base}, freq_ratio={self.freq_ratio:.6f}"
