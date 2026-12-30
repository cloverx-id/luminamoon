"""Seekable block-compressed multimodal binary container (`Lune` v1: `.lune`)."""

from __future__ import annotations

from array import array
from collections.abc import Iterator, Sequence
import json
from pathlib import Path
import struct
import sys
from typing import Any

from ._ffi import (
    LuneReader as _RawLuneReader,
    LuneWriter as _RawLuneWriter,
    is_lune_file as _raw_is_lune_file,
)
from .lune_string import LuneString

LUNE_MAGIC: bytes = b"LUNE\x01\x00\x00\x00"
LUNE_EXTENSION: str = ".lune"


def _normalize_token_dtype(dtype: str) -> str:
    norm = dtype.strip().lower()
    if norm in ("uint16", "u16"):
        return "uint16"
    if norm in ("uint32", "u32"):
        return "uint32"
    raise ValueError(f"Unknown Lune token dtype {dtype!r} (expected 'uint16' or 'uint32').")


def _pack_int_buffer(values: Any, dtype: str) -> tuple[bytes, int]:
    """Converts a PyTorch Tensor, NumPy ndarray, array, or int Sequence into LE bytes."""
    norm = _normalize_token_dtype(dtype)
    max_val = 0xFFFF if norm == "uint16" else 0xFFFF_FFFF

    if hasattr(values, "detach") and hasattr(values, "cpu") and hasattr(values, "numpy"):
        values = values.detach().cpu().contiguous().reshape(-1).numpy()

    if hasattr(values, "__array_interface__"):
        import numpy as np

        arr = np.ascontiguousarray(values).reshape(-1)
        if arr.dtype.kind not in ("u", "i"):
            raise ValueError(f"Lune token buffer requires an integer array, got {arr.dtype}.")
        if arr.size > 0:
            if not (
                (norm == "uint16" and arr.dtype == np.uint16)
                or (norm == "uint32" and arr.dtype == np.uint32)
            ):
                lo = int(arr.min())
                hi = int(arr.max())
                if lo < 0 or hi > max_val:
                    hint = "; use dtype='uint32'" if norm == "uint16" else ""
                    raise ValueError(
                        f"Lune {norm} buffer values [{lo}, {hi}] out of range [0, {max_val}]{hint}."
                    )
        target_np = np.dtype("<u2") if norm == "uint16" else np.dtype("<u4")
        return arr.astype(target_np, copy=False).tobytes(), int(arr.size)

    typecode = "H" if norm == "uint16" else "I"
    try:
        buf = array(typecode, (int(v) for v in values))
    except OverflowError as exc:
        hint = "; use dtype='uint32'" if norm == "uint16" else ""
        raise ValueError(
            f"Lune {norm} buffer value out of range [0, {max_val}]{hint}."
        ) from exc
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes(), len(buf)


def _require_writer() -> Any:
    if _RawLuneWriter is None:
        raise RuntimeError("LuneWriter requires the compiled Rust dataloader extension.")
    return _RawLuneWriter


def _require_reader() -> Any:
    if _RawLuneReader is None:
        raise RuntimeError("LuneReader requires the compiled Rust dataloader extension.")
    return _RawLuneReader


def is_lune_file(path: str | Path) -> bool:
    """Returns True if `path` starts with a valid Lune v1 magic header (extension-agnostic)."""
    if _raw_is_lune_file is not None:
        return bool(_raw_is_lune_file(str(path)))
    try:
        with open(path, "rb") as fh:
            return fh.read(8) == LUNE_MAGIC
    except OSError:
        return False


class LuneWriter:
    """Temp-file-staged writer for seekable block-compressed `.lune` files.

    Flushes, syncs, and renames on finish. Supports `text` (`LuneString`), `image`
    (auto-skipping compression on JPEG/PNG/WebP), `raw_rgb` (uncompressed pre-decoded RGB),
    `tokens` (`uint16` default or `uint32`), and `multimodal` blocks with codecs `none`,
    `lz4` (default), or `zstd`.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        modality: str = "text",
        codec: str = "lz4",
        metadata: dict[str, Any] | str | None = None,
    ) -> None:
        meta_str = json.dumps(metadata) if isinstance(metadata, dict) else metadata
        self._raw: Any = _require_writer()(str(path), modality, codec, meta_str)
        self._finished = False

    def write_text_block(self, texts: LuneString | Sequence[str]) -> None:
        if isinstance(texts, LuneString):
            self._raw.write_text_block(texts._raw)
        else:
            self._raw.write_text_list(list(texts))

    def write_text_blocks_parallel(self, blocks: Sequence[LuneString]) -> None:
        """Compresses and CRC32-hashes multiple `LuneString` blocks in parallel via Rayon."""
        self._raw.write_text_blocks_parallel([b._raw for b in blocks])

    def write_image_block(self, images: Sequence[bytes | bytearray | memoryview]) -> None:
        self._raw.write_image_block([bytes(img) for img in images])

    def write_token_block(
        self,
        flat_ids: Any,
        offsets: Any | None = None,
        *,
        dtype: str = "uint16",
    ) -> None:
        """Writes one seekable token block from a Tensor, ndarray, or int sequence.

        Defaults to `uint16` (2 bytes/token, valid for vocab sizes up to 65,536). When
        `offsets` is omitted, stores `flat_ids` as a single contiguous row `[0, len(flat_ids)]`.
        """
        norm = _normalize_token_dtype(dtype)
        ids_bytes, n_ids = _pack_int_buffer(flat_ids, norm)
        if offsets is None:
            if n_ids > 0xFFFF_FFFF:
                raise ValueError("Token block length exceeds uint32 offset limit.")
            off_bytes = struct.pack("<2I", 0, n_ids)
        else:
            off_bytes, _ = _pack_int_buffer(offsets, "uint32")
        if norm == "uint16":
            self._raw.write_token_block_u16_bytes(ids_bytes, off_bytes)
        else:
            self._raw.write_token_block_u32_bytes(ids_bytes, off_bytes)

    def write_token_stream(
        self,
        flat_ids: Any,
        *,
        block_tokens: int = 1_048_576,
        dtype: str = "uint16",
    ) -> int:
        """Streams a large 1D token Tensor/ndarray/sequence into seekable Lune blocks."""
        if block_tokens < 1:
            raise ValueError("block_tokens must be >= 1.")
        norm = _normalize_token_dtype(dtype)
        if hasattr(flat_ids, "detach") and hasattr(flat_ids, "cpu") and hasattr(flat_ids, "numpy"):
            flat_ids = flat_ids.detach().cpu().contiguous().reshape(-1).numpy()
        elif hasattr(flat_ids, "__array_interface__"):
            import numpy as np

            flat_ids = np.ascontiguousarray(flat_ids).reshape(-1)
        total = len(flat_ids)
        if total == 0:
            return 0
        blocks_written = 0
        for start in range(0, total, block_tokens):
            self.write_token_block(flat_ids[start : start + block_tokens], dtype=norm)
            blocks_written += 1
        return blocks_written

    def write_multimodal_block(
        self,
        texts: LuneString | Sequence[str],
        images: Sequence[bytes | bytearray | memoryview] = (),
        token_ids: Sequence[int] = (),
        token_offsets: Sequence[int] = (),
        *,
        token_dtype: str = "uint16",
    ) -> None:
        st = texts if isinstance(texts, LuneString) else LuneString.from_list(list(texts))
        norm = _normalize_token_dtype(token_dtype)
        ids_list = [int(i) for i in token_ids]
        off_list = [int(o) for o in token_offsets]
        if norm == "uint16":
            for v in ids_list:
                if v < 0 or v > 0xFFFF:
                    raise ValueError(
                        f"Multimodal token ID {v} out of uint16 range [0, 65535]; use token_dtype='uint32'."
                    )
            self._raw.write_multimodal_block_u16(
                st._raw,
                [bytes(img) for img in images],
                ids_list,
                off_list,
            )
        else:
            self._raw.write_multimodal_block(
                st._raw,
                [bytes(img) for img in images],
                ids_list,
                off_list,
            )

    def write_raw_rgb_block(
        self,
        widths: Sequence[int],
        heights: Sequence[int],
        labels: Sequence[int],
        rgb_blobs: Sequence[bytes | bytearray | memoryview],
    ) -> None:
        """Writes a pre-decoded RGB image block (uncompressed) for direct vision loading."""
        self._raw.write_raw_rgb_block(
            [int(w) for w in widths],
            [int(h) for h in heights],
            [int(lbl) for lbl in labels],
            [bytes(b) for b in rgb_blobs],
        )

    def finish(self) -> int:
        if self._finished:
            return 0
        self._finished = True
        return int(self._raw.finish())

    def __enter__(self) -> LuneWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None and not self._finished:
            self.finish()
        elif exc_type is not None and not self._finished:
            self._finished = True
            if hasattr(self._raw, "abort"):
                self._raw.abort()


class LuneReader:
    """Block-indexed random-access reader for `.lune` files.

    Identifies files via the 64-byte magic header + CRC32 regardless of filename extension.
    """

    def __init__(self, raw: Any) -> None:
        self._raw: Any = raw

    @classmethod
    def open(cls, path: str | Path) -> LuneReader:
        return cls(_require_reader().open(str(path)))

    @property
    def num_blocks(self) -> int:
        return int(self._raw.num_blocks)

    @property
    def total_rows(self) -> int:
        return int(self._raw.total_rows)

    @property
    def modality(self) -> str:
        return str(self._raw.modality)

    @property
    def codec(self) -> str:
        return str(self._raw.codec)

    @property
    def metadata(self) -> dict[str, Any] | str | None:
        raw_meta = self._raw.metadata
        if raw_meta is None:
            return None
        try:
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return str(raw_meta)

    def __len__(self) -> int:
        return self.total_rows

    def read_text_block(self, block_idx: int) -> LuneString:
        return LuneString(self._raw.read_text_block(int(block_idx)))

    def read_text_blocks_parallel(
        self, block_indices: Sequence[int] | None = None
    ) -> list[LuneString]:
        """Reads and decompresses multiple text blocks in parallel across Rayon threads."""
        idxs = list(range(self.num_blocks)) if block_indices is None else [int(i) for i in block_indices]
        return [LuneString(st) for st in self._raw.read_text_blocks_parallel(idxs)]

    def read_text_slice(self, row_start: int, count: int) -> LuneString:
        return LuneString(self._raw.read_text_slice(int(row_start), int(count)))

    def read_image_block(self, block_idx: int) -> list[bytes]:
        return [bytes(b) for b in self._raw.read_image_block(int(block_idx))]

    def read_token_block(self, block_idx: int) -> tuple[list[int], list[int]]:
        ids, offsets = self._raw.read_token_block(int(block_idx))
        return list(ids), list(offsets)

    def read_token_block_buffers(self, block_idx: int) -> tuple[bytes, bytes, str]:
        """Reads raw contiguous little-endian `(ids_bytes, offsets_bytes, dtype)` without Python int loops."""
        ids_bytes, off_bytes, dtype = self._raw.read_token_block_buffers(int(block_idx))
        return bytes(ids_bytes), bytes(off_bytes), str(dtype)

    def read_token_block_numpy(self, block_idx: int) -> tuple[Any, Any]:
        """Reads a token block directly as contiguous NumPy arrays `(ids, offsets)`."""
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError(
                'NumPy is required for read_token_block_numpy(). Install it via `pip install "luminamoon[numpy]"` or `pip install numpy`.'
            ) from exc

        ids_bytes, off_bytes, dtype = self.read_token_block_buffers(block_idx)
        np_dtype = np.dtype("<u2") if dtype == "uint16" else np.dtype("<u4")
        ids = np.frombuffer(ids_bytes, dtype=np_dtype)
        offsets = np.frombuffer(off_bytes, dtype=np.dtype("<u4"))
        return ids, offsets

    def read_token_block_torch(
        self,
        block_idx: int,
        *,
        device: str | Any = "cpu",
        dtype: Any | None = None,
    ) -> tuple[Any, Any]:
        """Reads a token block directly as PyTorch tensors `(ids, offsets)`."""
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                'PyTorch is required for read_token_block_torch(). Install it via `pip install "luminamoon[torch]"` or `pip install torch`.'
            ) from exc

        ids_bytes, off_bytes, stored_dtype = self.read_token_block_buffers(block_idx)
        if stored_dtype == "uint16":
            if ids_bytes:
                ids_t = torch.frombuffer(bytearray(ids_bytes), dtype=torch.uint16)
            else:
                ids_t = torch.empty((0,), dtype=torch.uint16)
        else:
            if ids_bytes:
                u32_arr = array("I")
                u32_arr.frombytes(ids_bytes)
                if sys.byteorder != "little":
                    u32_arr.byteswap()
                ids_t = torch.tensor(u32_arr, dtype=torch.int64)
            else:
                ids_t = torch.empty((0,), dtype=torch.int64)
        if dtype is not None and ids_t.dtype != dtype:
            ids_t = ids_t.to(dtype=dtype)
        if off_bytes:
            off_t = torch.frombuffer(bytearray(off_bytes), dtype=torch.int32)
        else:
            off_t = torch.empty((0,), dtype=torch.int32)
        return ids_t.to(device), off_t.to(device)

    def read_raw_rgb_block(self, block_idx: int) -> dict[str, Any]:
        """Reads a pre-decoded RGB image block returning widths, heights, labels, offsets, and payload."""
        widths, heights, labels, offsets, payload = self._raw.read_raw_rgb_block(int(block_idx))
        return {
            "widths": list(widths),
            "heights": list(heights),
            "labels": list(labels),
            "offsets": list(offsets),
            "payload": bytes(payload),
        }

    def read_multimodal_block(
        self, block_idx: int
    ) -> tuple[LuneString, list[bytes], list[int], list[int]]:
        st_raw, imgs, ids, offsets = self._raw.read_multimodal_block(int(block_idx))
        return LuneString(st_raw), [bytes(b) for b in imgs], list(ids), list(offsets)

    def iter_text_blocks(self) -> Iterator[LuneString]:
        for i in range(self.num_blocks):
            yield self.read_text_block(i)

    def iter_token_blocks_numpy(self) -> Iterator[tuple[Any, Any]]:
        for i in range(self.num_blocks):
            yield self.read_token_block_numpy(i)

    def iter_token_blocks_torch(
        self,
        *,
        device: str | Any = "cpu",
        dtype: Any | None = None,
    ) -> Iterator[tuple[Any, Any]]:
        for i in range(self.num_blocks):
            yield self.read_token_block_torch(i, device=device, dtype=dtype)


__all__ = ["LUNE_EXTENSION", "LUNE_MAGIC", "LuneReader", "LuneWriter", "is_lune_file"]
