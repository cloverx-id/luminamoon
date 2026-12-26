"""Seekable block-compressed multimodal binary container (`LMST` v1: `.st` / `.stringtensor`)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import json
from pathlib import Path
from typing import Any

from ._ffi import (
    LMSTReader as _RawLMSTReader,
    LMSTWriter as _RawLMSTWriter,
    is_lmst_file as _raw_is_lmst_file,
)
from .string_tensor import StringTensor

LMST_MAGIC: bytes = b"LMST\x01\x00\x00\x00"


def _require_writer() -> Any:
    if _RawLMSTWriter is None:
        raise RuntimeError("LMSTWriter requires the compiled Rust dataloader extension.")
    return _RawLMSTWriter


def _require_reader() -> Any:
    if _RawLMSTReader is None:
        raise RuntimeError("LMSTReader requires the compiled Rust dataloader extension.")
    return _RawLMSTReader


def is_lmst_file(path: str | Path) -> bool:
    """Returns True if `path` starts with a valid LMST v1 magic header (extension-agnostic)."""
    if _raw_is_lmst_file is not None:
        return bool(_raw_is_lmst_file(str(path)))
    try:
        with open(path, "rb") as fh:
            return fh.read(8) == LMST_MAGIC
    except OSError:
        return False


class LMSTWriter:
    """Atomic crash-safe writer for seekable block-compressed `.st` / `.stringtensor` files.

    Supports `text` (`StringTensor`), `image` (auto-skipping compression on JPEG/PNG/WebP),
    `tokens`, and `multimodal` blocks with codecs `none`, `lz4` (default), or `zstd`.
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

    def write_text_block(self, texts: StringTensor | Sequence[str]) -> None:
        if isinstance(texts, StringTensor):
            self._raw.write_text_block(texts._raw)
        else:
            self._raw.write_text_list(list(texts))

    def write_text_blocks_parallel(self, blocks: Sequence[StringTensor]) -> None:
        """Compresses and CRC32-hashes multiple `StringTensor` blocks in parallel via Rayon."""
        self._raw.write_text_blocks_parallel([b._raw for b in blocks])

    def write_image_block(self, images: Sequence[bytes | bytearray | memoryview]) -> None:
        self._raw.write_image_block([bytes(img) for img in images])

    def write_token_block(self, flat_ids: Sequence[int], offsets: Sequence[int]) -> None:
        self._raw.write_token_block([int(i) for i in flat_ids], [int(o) for o in offsets])

    def write_multimodal_block(
        self,
        texts: StringTensor | Sequence[str],
        images: Sequence[bytes | bytearray | memoryview] = (),
        token_ids: Sequence[int] = (),
        token_offsets: Sequence[int] = (),
    ) -> None:
        st = texts if isinstance(texts, StringTensor) else StringTensor.from_list(list(texts))
        self._raw.write_multimodal_block(
            st._raw,
            [bytes(img) for img in images],
            [int(i) for i in token_ids],
            [int(o) for o in token_offsets],
        )

    def finish(self) -> int:
        if self._finished:
            return 0
        self._finished = True
        return int(self._raw.finish())

    def __enter__(self) -> LMSTWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None and not self._finished:
            self.finish()


class LMSTReader:
    """Lock-free O(1) random-access reader for `.st` / `.stringtensor` LMST files.

    Identifies files via the 64-byte magic header + CRC32 regardless of filename extension.
    """

    def __init__(self, raw: Any) -> None:
        self._raw: Any = raw

    @classmethod
    def open(cls, path: str | Path) -> LMSTReader:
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

    def read_text_block(self, block_idx: int) -> StringTensor:
        return StringTensor(self._raw.read_text_block(int(block_idx)))

    def read_text_blocks_parallel(
        self, block_indices: Sequence[int] | None = None
    ) -> list[StringTensor]:
        """Reads and decompresses multiple text blocks in parallel across Rayon threads."""
        idxs = list(range(self.num_blocks)) if block_indices is None else [int(i) for i in block_indices]
        return [StringTensor(st) for st in self._raw.read_text_blocks_parallel(idxs)]

    def read_text_slice(self, row_start: int, count: int) -> StringTensor:
        return StringTensor(self._raw.read_text_slice(int(row_start), int(count)))

    def read_image_block(self, block_idx: int) -> list[bytes]:
        return [bytes(b) for b in self._raw.read_image_block(int(block_idx))]

    def read_token_block(self, block_idx: int) -> tuple[list[int], list[int]]:
        ids, offsets = self._raw.read_token_block(int(block_idx))
        return list(ids), list(offsets)

    def read_multimodal_block(
        self, block_idx: int
    ) -> tuple[StringTensor, list[bytes], list[int], list[int]]:
        st_raw, imgs, ids, offsets = self._raw.read_multimodal_block(int(block_idx))
        return StringTensor(st_raw), [bytes(b) for b in imgs], list(ids), list(offsets)

    def iter_text_blocks(self) -> Iterator[StringTensor]:
        for i in range(self.num_blocks):
            yield self.read_text_block(i)


__all__ = ["LMST_MAGIC", "LMSTReader", "LMSTWriter", "is_lmst_file"]
