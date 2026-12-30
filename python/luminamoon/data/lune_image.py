from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._ffi import (
    LuneImage as _RawLuneImage,
    dhash_hamming,
    dhash_image_blobs,
    filter_image_headers,
    inspect_image_headers,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

DEFAULT_MAX_IMAGE_PIXELS = 67_108_864


def _normalize_size(size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, int):
        if size <= 0:
            raise ValueError("Image size must be positive")
        return (size, size)
    if len(size) != 2:
        raise ValueError("Image size must be an int or (height, width) tuple")
    h, w = int(size[0]), int(size[1])
    if h <= 0 or w <= 0:
        raise ValueError("Image height and width must be positive")
    return (h, w)


class LuneImage:
    """Contiguous Rust-backed batch of RGB `uint8` images.

    Supports both variable-resolution (ragged) batches and uniform `[B, H, W, 3]` batches
    without per-image Python / PIL objects, with zero-copy NumPy export and direct
    decode-into-PyTorch (including pinned GPU-ready memory) via Rayon + SIMD.
    """

    def __init__(self, raw: _RawLuneImage) -> None:
        self._raw = raw

    @classmethod
    def from_numpy(cls, array: Any) -> LuneImage:
        """Constructs a uniform `[B, H, W, 3]` LuneImage from a `uint8` NumPy array."""
        import numpy as np

        arr = np.ascontiguousarray(array, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = arr[None, ...]
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"Expected uint8 [B, H, W, 3] or [H, W, 3] array, got {arr.shape}")
        b, h, w, _ = arr.shape
        return cls(_RawLuneImage.from_uniform_ptr(arr.ctypes.data, arr.nbytes, b, h, w))

    @classmethod
    def from_torch(cls, tensor: torch.Tensor) -> LuneImage:
        """Constructs a uniform `[B, H, W, 3]` LuneImage from a CPU `uint8` PyTorch tensor (`NHWC` or `NCHW`)."""
        import torch

        t = tensor.detach().cpu()
        if t.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 tensor, got {t.dtype}")
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.ndim != 4:
            raise ValueError(f"Expected 3D or 4D uint8 tensor, got shape {tuple(t.shape)}")
        if t.shape[-1] != 3 and t.shape[1] == 3:
            t = t.permute(0, 2, 3, 1)
        if t.shape[-1] != 3:
            raise ValueError(f"Expected 3-channel RGB tensor, got shape {tuple(t.shape)}")
        t = t.contiguous()
        b, h, w, _ = t.shape
        return cls(_RawLuneImage.from_uniform_ptr(t.data_ptr(), t.numel(), b, h, w))

    @classmethod
    def decode_batch(
        cls,
        blobs: Sequence[bytes],
        *,
        max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    ) -> LuneImage:
        """Decodes JPEG/PNG/WebP/BMP byte blobs (or Arrow/HF dicts) in parallel into a contiguous LuneImage."""
        return cls(_RawLuneImage.decode_batch(blobs, max_pixels=max_pixels))

    @classmethod
    def decode_resize_batch(
        cls,
        blobs: Sequence[bytes],
        size: int | tuple[int, int],
        *,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    ) -> LuneImage:
        """Fused parallel decode + crop/resize into a uniform `[B, H, W, 3]` LuneImage."""
        out_h, out_w = _normalize_size(size)
        return cls(
            _RawLuneImage.decode_resize_batch(
                blobs,
                out_h,
                out_w,
                mode=mode,
                filter=filter,
                resize_shorter=resize_shorter,
                scale_min=float(scale[0]),
                scale_max=float(scale[1]),
                ratio_min=float(ratio[0]),
                ratio_max=float(ratio[1]),
                seed=int(seed),
                pad_value=int(pad_value),
                max_pixels=max_pixels,
            )
        )

    @classmethod
    def decode_resize_files(
        cls,
        paths: Sequence[str | Path],
        size: int | tuple[int, int],
        *,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    ) -> LuneImage:
        """Fused parallel file read + decode + crop/resize into a uniform LuneImage."""
        out_h, out_w = _normalize_size(size)
        str_paths = [str(p) for p in paths]
        return cls(
            _RawLuneImage.decode_resize_files(
                str_paths,
                out_h,
                out_w,
                mode=mode,
                filter=filter,
                resize_shorter=resize_shorter,
                scale_min=float(scale[0]),
                scale_max=float(scale[1]),
                ratio_min=float(ratio[0]),
                ratio_max=float(ratio[1]),
                seed=int(seed),
                pad_value=int(pad_value),
                max_pixels=max_pixels,
            )
        )

    @classmethod
    def decode_resize_to_torch(
        cls,
        blobs: Sequence[bytes],
        size: int | tuple[int, int],
        *,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        seed: int = 0,
        pad_value: int = 0,
        pin_memory: bool = False,
        layout: str = "nhwc",
        out: torch.Tensor | None = None,
        max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    ) -> torch.Tensor:
        """Zero-copy parallel decode + crop/resize directly into a `uint8` PyTorch tensor.

        When `out` is provided (`uint8`, contiguous `[B, H, W, 3]`), Rayon writes directly
        into the caller's reusable buffer with zero allocation.
        """
        import torch

        out_h, out_w = _normalize_size(size)
        batch = len(blobs)
        if layout not in ("nhwc", "nchw"):
            raise ValueError(f"Unsupported layout '{layout}'. Expected 'nhwc' or 'nchw'.")

        if out is not None:
            if (
                out.device.type != "cpu"
                or out.dtype != torch.uint8
                or not out.is_contiguous()
                or tuple(out.shape) != (batch, out_h, out_w, 3)
            ):
                raise ValueError(
                    f"out buffer must be a contiguous CPU uint8 tensor of shape {(batch, out_h, out_w, 3)}, "
                    f"got {out.device} {out.dtype} {tuple(out.shape)}"
                )
            buf = out
        else:
            use_pin = bool(pin_memory and torch.cuda.is_available())
            buf = torch.empty((batch, out_h, out_w, 3), dtype=torch.uint8, pin_memory=use_pin)
        if batch > 0:
            _RawLuneImage.decode_resize_into(
                blobs,
                buf.data_ptr(),
                buf.numel(),
                out_h,
                out_w,
                mode=mode,
                filter=filter,
                resize_shorter=resize_shorter,
                scale_min=float(scale[0]),
                scale_max=float(scale[1]),
                ratio_min=float(ratio[0]),
                ratio_max=float(ratio[1]),
                seed=int(seed),
                pad_value=int(pad_value),
                max_pixels=max_pixels,
            )
        if layout == "nchw":
            return buf.permute(0, 3, 1, 2).contiguous()
        return buf

    @classmethod
    def decode_resize_files_to_torch(
        cls,
        paths: Sequence[str | Path],
        size: int | tuple[int, int],
        *,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        seed: int = 0,
        pad_value: int = 0,
        pin_memory: bool = False,
        layout: str = "nhwc",
        max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    ) -> torch.Tensor:
        """Zero-copy parallel disk read + decode + crop/resize directly into a `uint8` PyTorch tensor."""
        import torch

        out_h, out_w = _normalize_size(size)
        str_paths = [str(p) for p in paths]
        batch = len(str_paths)
        if layout not in ("nhwc", "nchw"):
            raise ValueError(f"Unsupported layout '{layout}'. Expected 'nhwc' or 'nchw'.")

        use_pin = bool(pin_memory and torch.cuda.is_available())
        buf = torch.empty((batch, out_h, out_w, 3), dtype=torch.uint8, pin_memory=use_pin)
        if batch > 0:
            _RawLuneImage.decode_resize_files_into(
                str_paths,
                buf.data_ptr(),
                buf.numel(),
                out_h,
                out_w,
                mode=mode,
                filter=filter,
                resize_shorter=resize_shorter,
                scale_min=float(scale[0]),
                scale_max=float(scale[1]),
                ratio_min=float(ratio[0]),
                ratio_max=float(ratio[1]),
                seed=int(seed),
                pad_value=int(pad_value),
                max_pixels=max_pixels,
            )
        if layout == "nchw":
            return buf.permute(0, 3, 1, 2).contiguous()
        return buf

    def resize(
        self,
        size: int | tuple[int, int],
        *,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        seed: int = 0,
        pad_value: int = 0,
    ) -> LuneImage:
        """Resizes all images in this batch into a new uniform `[B, H, W, 3]` LuneImage."""
        out_h, out_w = _normalize_size(size)
        return LuneImage(
            self._raw.resize(
                out_h,
                out_w,
                mode=mode,
                filter=filter,
                resize_shorter=resize_shorter,
                scale_min=float(scale[0]),
                scale_max=float(scale[1]),
                ratio_min=float(ratio[0]),
                ratio_max=float(ratio[1]),
                seed=int(seed),
                pad_value=int(pad_value),
            )
        )

    def dhash(self) -> list[int]:
        """Computes 64-bit perceptual difference hashes (`dHash`) for all images in parallel."""
        return self._raw.dhash()

    def to_numpy(self, *, copy: bool = False) -> np.ndarray:
        """Exports a uniform LuneImage as a `[B, H, W, 3]` `uint8` NumPy array (zero-copy when `copy=False`)."""
        import numpy as np

        if not self.is_uniform:
            if len(self) == 0:
                return np.empty((0, 0, 0, 3), dtype=np.uint8)
            raise ValueError(
                "to_numpy() requires a uniform LuneImage. Call .resize((H, W)) first for ragged batches."
            )
        if hasattr(self._raw, "__array_interface__"):
            arr = np.asarray(self._raw)
            return arr.copy() if copy else arr
        shape = self.uniform_shape
        assert shape is not None
        arr = np.frombuffer(self._raw.to_bytes(), dtype=np.uint8).reshape(shape)
        return arr.copy() if copy else arr

    def to_torch(
        self,
        *,
        layout: str = "nhwc",
        pin_memory: bool = False,
    ) -> torch.Tensor:
        """Exports a uniform LuneImage as a `uint8` PyTorch tensor (`[B, H, W, 3]` or `[B, 3, H, W]`)."""
        import torch

        if layout not in ("nhwc", "nchw"):
            raise ValueError(f"Unsupported layout '{layout}'. Expected 'nhwc' or 'nchw'.")
        shape = self.uniform_shape
        if shape is None:
            if len(self) == 0:
                return torch.empty((0, 0, 0, 3) if layout == "nhwc" else (0, 3, 0, 0), dtype=torch.uint8)
            raise ValueError(
                "to_torch() requires a uniform LuneImage. Call .resize((H, W)) first for ragged batches."
            )
        use_pin = bool(pin_memory and torch.cuda.is_available())
        out = torch.empty(shape, dtype=torch.uint8, pin_memory=use_pin)
        if out.numel() > 0:
            self._raw.copy_into_ptr(out.data_ptr(), out.numel())
        if layout == "nchw":
            return out.permute(0, 3, 1, 2).contiguous()
        return out

    def to_bytes(self) -> bytes:
        return self._raw.to_bytes()

    def image_bytes(self, index: int) -> bytes:
        return self._raw.image_bytes(index)

    def __len__(self) -> int:
        return len(self._raw)

    @property
    def nbytes(self) -> int:
        return self._raw.nbytes

    @property
    def is_uniform(self) -> bool:
        return self._raw.is_uniform

    @property
    def uniform_shape(self) -> tuple[int, int, int, int] | None:
        return self._raw.uniform_shape

    @property
    def shapes(self) -> list[tuple[int, int, int]]:
        return self._raw.shapes

    def __repr__(self) -> str:
        return repr(self._raw)


__all__ = [
    "DEFAULT_MAX_IMAGE_PIXELS",
    "LuneImage",
    "dhash_hamming",
    "dhash_image_blobs",
    "filter_image_headers",
    "inspect_image_headers",
]
