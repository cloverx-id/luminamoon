from __future__ import annotations

from collections.abc import Iterator, Sequence
import os
import struct
from typing import TYPE_CHECKING, Any, overload
import warnings

from ._ffi import LuneString as _RawLuneString

if TYPE_CHECKING:
    import numpy as np
    import polars as pl
    import pyarrow as pa
    import torch

_SUPPRESS_WARNING_VALUES = frozenset({"1", "true", "yes", "on"})


def _warnings_suppressed() -> bool:
    return (
        os.environ.get("LUMINAMOON_SUPPRESS_WARNINGS", "").strip().lower()
        in _SUPPRESS_WARNING_VALUES
    )


def _warn_string_tensor_deprecated(*, stacklevel: int = 2) -> None:
    if not _warnings_suppressed():
        warnings.warn(
            "StringTensor is deprecated and will be removed in 2.5.0 "
            "(minimum 3-minor compatibility window). Use LuneString instead, or set "
            "LUMINAMOON_SUPPRESS_WARNINGS=1 to silence this warning.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )


def _resolve_return_lune_string(
    return_lune_string: bool | None,
    return_string_tensor: bool | None,
    *,
    stacklevel: int = 3,
) -> bool:
    if return_string_tensor is not None:
        if return_lune_string is not None and bool(return_lune_string) != bool(
            return_string_tensor
        ):
            raise ValueError(
                "Conflicting values passed for 'return_lune_string' and deprecated 'return_string_tensor'."
            )
        if not _warnings_suppressed():
            warnings.warn(
                "Parameter 'return_string_tensor' is deprecated and will be removed in 2.5.0 "
                "(minimum 3-minor compatibility window). Use 'return_lune_string' instead, or set "
                "LUMINAMOON_SUPPRESS_WARNINGS=1 to silence this warning.",
                DeprecationWarning,
                stacklevel=stacklevel,
            )
        return bool(return_string_tensor)
    return bool(return_lune_string) if return_lune_string is not None else False


class LuneString:
    """Contiguous UTF-8 text batch container with Arrow Utf8View CPU layout and flat GPU buffers.

    1. CPU Layout (Apache Arrow `Utf8View` / `ByteView` binary-compatible 16-byte views):
       - `len <= 12`: `[len: u32][inline: [u8; 12]]` (zero heap pointer, zero dereferencing).
       - `len > 12`:  `[len: u32][prefix: [u8; 4]][buffer_index: u32][offset: u32]`.
       - Implements the Arrow PyCapsule Interface (`__arrow_c_schema__`, `__arrow_c_array__`)
         for columnar exchange with PyArrow, Polars, and DuckDB.

    2. GPU Layout (Contiguous Offset + Payload Buffer):
       - Contiguous `uint32` offsets buffer `[0, offset_1, ..., offset_N]` of length `N + 1`.
       - Contiguous `uint8` UTF-8 character payload buffer for CUDA / CubeCL / PyTorch kernels.
    """

    def __init__(self, items: Sequence[str] | _RawLuneString | None = None) -> None:
        if isinstance(items, _RawLuneString):
            self._raw = items
        elif items is None:
            self._raw = _RawLuneString.from_list([])
        else:
            self._raw = _RawLuneString.from_list(list(items))

    @classmethod
    def from_list(cls, strings: Sequence[str]) -> LuneString:
        """Constructs LuneString from a sequence of Python strings."""
        return cls(_RawLuneString.from_list(list(strings)))

    @classmethod
    def from_gpu_buffers(
        cls,
        offsets: Sequence[int] | bytes | bytearray | memoryview | Any,
        payload: bytes | bytearray | memoryview | Any,
    ) -> LuneString:
        """Constructs LuneString from contiguous buffers `(offsets, payload)`."""
        offsets_any: Any = offsets
        if hasattr(offsets_any, "cpu"):
            offsets_any = offsets_any.cpu()
        if hasattr(offsets_any, "numpy"):
            offsets_any = offsets_any.numpy()
        if hasattr(offsets_any, "tolist"):
            raw_offsets = [int(x) for x in offsets_any.tolist()]
        elif isinstance(offsets_any, (bytes, bytearray, memoryview)):
            if len(offsets_any) % 4 != 0:
                raise ValueError(
                    "Corrupted GPU offsets buffer: byte length must be a multiple of 4"
                )
            num_offsets = len(offsets_any) // 4
            raw_offsets = list(struct.unpack(f"<{num_offsets}I", bytes(offsets_any)))
        else:
            raw_offsets = [int(x) for x in offsets_any]

        payload_any: Any = payload
        if hasattr(payload_any, "cpu"):
            payload_any = payload_any.cpu()
        if hasattr(payload_any, "numpy"):
            payload_any = payload_any.numpy()
        if hasattr(payload_any, "tobytes"):
            raw_payload = payload_any.tobytes()
        elif not isinstance(payload_any, bytes):
            raw_payload = bytes(payload_any)
        else:
            raw_payload = payload_any

        return cls(_RawLuneString.from_gpu_buffers(raw_offsets, raw_payload))

    @classmethod
    def from_numpy(cls, array: Any) -> LuneString:
        """Constructs LuneString from a NumPy 1D array of strings or objects."""
        return cls.from_list(["" if x is None else str(x) for x in array.tolist()])

    @classmethod
    def from_arrow(cls, array: Any) -> LuneString:
        """Constructs LuneString from any Arrow string / string_view / Polars Series object.

        Uses the Arrow PyCapsule Interface (`__arrow_c_array__`) when supported by the Rust backend.
        """
        if hasattr(_RawLuneString, "from_arrow") and hasattr(array, "__arrow_c_array__"):
            return cls(_RawLuneString.from_arrow(array))
        return cls.from_list(["" if x is None else str(x) for x in array.to_pylist()])

    def __arrow_c_schema__(self) -> Any:
        if hasattr(self._raw, "__arrow_c_schema__"):
            return self._raw.__arrow_c_schema__()
        return self.to_arrow(zero_copy=True).__arrow_c_schema__()

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        if hasattr(self._raw, "__arrow_c_array__"):
            return self._raw.__arrow_c_array__(requested_schema)
        return self.to_arrow(zero_copy=True).__arrow_c_array__(requested_schema)

    def to_gpu_buffers(self) -> tuple[bytes, bytes]:
        """Exports contiguous GPU buffers: `(offsets_bytes, payload_bytes)`."""
        return self._raw.to_gpu_buffers()

    def to_offsets(self) -> list[int]:
        """Returns the list of uint32 offsets of length `N + 1`."""
        return self._raw.to_offsets()

    def to_payload(self) -> bytes:
        """Returns the raw contiguous UTF-8 payload bytes."""
        return self._raw.to_payload()

    def to_numpy_gpu(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns GPU-ready contiguous buffers as NumPy arrays: `(offsets_u32, payload_u8)`."""
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError(
                'NumPy is required for to_numpy_gpu(). Install it via `pip install "luminamoon[numpy]"` or `pip install numpy`.'
            ) from exc

        offset_bytes, payload_bytes = self.to_gpu_buffers()
        offsets = np.frombuffer(offset_bytes, dtype=np.uint32)
        payload = np.frombuffer(payload_bytes, dtype=np.uint8)
        return offsets, payload

    def to_packed_bytes(
        self,
        device: str | Any = "cpu",
        *,
        pin_memory: bool = False,
    ) -> Any:
        """Exports to a `PackedByteTensor` (`offsets` + `payload`) on the target device."""
        from .packed_bytes import PackedByteTensor

        return PackedByteTensor.from_lune_string(self, device=device, pin_memory=pin_memory)

    def to_torch_gpu(self, device: str | Any = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """Returns GPU-ready contiguous buffers as PyTorch tensors: `(offsets_int32, payload_uint8)`."""
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                'PyTorch is required for to_torch_gpu(). Install it via `pip install "luminamoon[torch]"` or `pip install torch`.'
            ) from exc

        offset_bytes, payload_bytes = self.to_gpu_buffers()
        if len(payload_bytes) > 0x7FFF_FFFF:
            raise ValueError(
                f"LuneString payload ({len(payload_bytes)} bytes) exceeds signed int32 offset limit for PyTorch tensors."
            )
        if offset_bytes:
            offsets_tensor = torch.frombuffer(bytearray(offset_bytes), dtype=torch.int32).to(device)
        else:
            offsets_tensor = torch.empty((0,), dtype=torch.int32, device=device)
        if payload_bytes:
            payload_tensor = torch.frombuffer(bytearray(payload_bytes), dtype=torch.uint8).to(device)
        else:
            payload_tensor = torch.empty((0,), dtype=torch.uint8, device=device)
        return offsets_tensor, payload_tensor

    def to_arrow(self, zero_copy: bool = True) -> pa.Array:
        """Exports to Apache Arrow array (`string_view` via Arrow PyCapsule when Rust backend is active)."""
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError(
                "PyArrow is required for to_arrow(). Install it via `pip install pyarrow`."
            ) from exc

        if zero_copy:
            if hasattr(self._raw, "__arrow_c_array__") and hasattr(pa, "array"):
                try:
                    return pa.array(self)
                except Exception:
                    pass
            off_bytes, pay_bytes = self.to_gpu_buffers()
            return pa.StringArray.from_buffers(
                len(self),
                pa.py_buffer(off_bytes),
                pa.py_buffer(pay_bytes),
            )
        if hasattr(pa, "string_view"):
            return pa.array(self.to_list(), type=pa.string_view())
        return pa.array(self.to_list(), type=pa.string())

    def to_polars(self) -> pl.Series:
        """Exports LuneString directly to a Polars Series via Arrow PyCapsule / Arrow memory."""
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "Polars is required for to_polars(). Install it via `pip install polars pyarrow`."
            ) from exc

        res = pl.from_arrow(self.to_arrow(zero_copy=True))
        if isinstance(res, pl.Series):
            return res
        raise TypeError("Expected Polars Series from Arrow array")

    def __len__(self) -> int:
        return len(self._raw)

    @overload
    def __getitem__(self, index: int) -> str: ...

    @overload
    def __getitem__(self, index: slice) -> LuneString: ...

    def __getitem__(self, index: int | slice) -> str | LuneString:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return LuneString([self._raw[i] for i in range(start, stop, step)])
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("LuneString index out of range")
        return self._raw[index]

    def get(self, index: int) -> str | None:
        """Returns string at index or None if index out of bounds."""
        if index < 0:
            index += len(self)
        if 0 <= index < len(self):
            return self._raw.get(index)
        return None

    def to_list(self) -> list[str]:
        """Converts LuneString back to a list of Python strings."""
        return self._raw.to_list()

    def lengths(self) -> list[int]:
        """Returns byte lengths of all strings."""
        return self._raw.lengths()

    def is_inlined_mask(self) -> list[bool]:
        """Returns boolean mask indicating which strings are inlined (<= 12 bytes) on CPU."""
        return self._raw.is_inlined_mask()

    def total_bytes(self) -> int:
        """Returns total character bytes across all strings."""
        return self._raw.total_bytes()

    @property
    def inlined_count(self) -> int:
        """Number of strings inlined directly in the 16-byte CPU StringView struct."""
        return sum(1 for inlined in self._raw.is_inlined_mask() if inlined)

    @property
    def heap_count(self) -> int:
        """Number of strings stored in the referenced memory pool (> 12 bytes)."""
        return len(self._raw) - self.inlined_count

    def filter_by_length(
        self, min_len: int | None = None, max_len: int | None = None
    ) -> LuneString:
        """Filters strings by byte length range without Python GIL."""
        raw_min = 0 if min_len is None else max(0, int(min_len))
        if max_len is not None and int(max_len) < raw_min:
            return LuneString([])
        if max_len is not None and int(max_len) == 0:
            return LuneString([s for s in self.to_list() if len(s) == 0])
        raw_max = None if max_len is None else max(0, int(max_len))
        try:
            return LuneString(self._raw.filter_by_length(raw_min, raw_max))
        except TypeError:
            return LuneString(
                self._raw.filter_by_length(raw_min, 0 if raw_max is None else raw_max)
            )

    def filter_by_prefix(self, prefix: str) -> LuneString:
        """Fast SIMD-accelerated prefix filtering using 4-byte register comparison."""
        return LuneString(self._raw.filter_by_prefix(prefix))

    def hash_all(self) -> list[int]:
        """Calculates 64-bit XXH3 hashes in parallel across all CPU cores without Python GIL."""
        return self._raw.hash_all()

    def __iter__(self) -> Iterator[str]:
        for i in range(len(self)):
            yield self._raw[i]

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, LuneString):
            return self.to_list() == other.to_list()
        if isinstance(other, (list, tuple)):
            return self.to_list() == list(other)
        return False

    def __repr__(self) -> str:
        return f"LuneString(count={len(self)}, inlined={self.inlined_count}, heap={self.heap_count})"


class _DeprecatedStringTensorMeta(type):
    # Preserve isinstance/issubclass compatibility with LuneString across the 3-minor deprecation window
    # without matching unrelated user subclasses of StringTensor.
    def __instancecheck__(cls, instance: Any) -> bool:
        if cls is StringTensor:
            return isinstance(instance, LuneString)
        return super().__instancecheck__(instance)

    def __subclasscheck__(cls, subclass: type) -> bool:
        if cls is StringTensor:
            return issubclass(subclass, LuneString)
        return super().__subclasscheck__(subclass)


class StringTensor(LuneString, metaclass=_DeprecatedStringTensorMeta):
    """Deprecated alias for `LuneString` (scheduled for removal in 2.5.0)."""

    def __new__(cls, items: Sequence[str] | _RawLuneString | None = None) -> LuneString:  # type: ignore[misc]
        _warn_string_tensor_deprecated(stacklevel=3)
        if cls is StringTensor:
            return LuneString(items)
        return super().__new__(cls)

    @classmethod
    def from_list(cls, strings: Sequence[str]) -> LuneString:
        _warn_string_tensor_deprecated(stacklevel=3)
        return LuneString.from_list(strings)

    @classmethod
    def from_gpu_buffers(
        cls,
        offsets: Sequence[int] | bytes | bytearray | memoryview | Any,
        payload: bytes | bytearray | memoryview | Any,
    ) -> LuneString:
        _warn_string_tensor_deprecated(stacklevel=3)
        return LuneString.from_gpu_buffers(offsets, payload)

    @classmethod
    def from_numpy(cls, array: Any) -> LuneString:
        _warn_string_tensor_deprecated(stacklevel=3)
        return LuneString.from_numpy(array)

    @classmethod
    def from_arrow(cls, array: Any) -> LuneString:
        _warn_string_tensor_deprecated(stacklevel=3)
        return LuneString.from_arrow(array)


__all__ = ["LuneString", "StringTensor"]
