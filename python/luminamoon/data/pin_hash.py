"""Deterministic 128-bit hash-pinned streaming filter for reproducible document splits."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import os
from pathlib import Path
import struct
import threading
import time
from typing import Literal
import uuid

from ._ffi import StreamDeduplicator as _RawStreamDeduplicator
from .dedup import StreamDeduplicator

_MAGIC = b"LMPN"
_VERSION = 1
_ALGO_XXH3_128 = 1
_ALGO_BLAKE2B_128 = 2
_ALGO_NAMES = {
    _ALGO_XXH3_128: "xxh3_128",
    _ALGO_BLAKE2B_128: "blake2b_128",
}
_HEADER_STRUCT = struct.Struct("<4sHHQ")
_HASH_BYTES = 16
_MAX_U128 = (1 << 128) - 1


def _active_hash_algo_id() -> int:
    mod_name = getattr(_RawStreamDeduplicator, "__module__", "")
    return _ALGO_BLAKE2B_128 if "fallbacks" in mod_name else _ALGO_XXH3_128


def _validate_u128(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} entries must be int (not {type(value).__name__}).")
    if value < 0 or value > _MAX_U128:
        raise ValueError(f"{label} entry {value} is out of unsigned 128-bit range [0, 2**128 - 1].")
    return value


def _load_pin_file(path: str | Path, *, expected_algo_id: int | None = None) -> tuple[list[int], int]:
    src = Path(path)
    raw = src.read_bytes()
    if len(raw) < _HEADER_STRUCT.size:
        raise ValueError(f"Invalid hash-pin file '{src}': file is shorter than the 16-byte header.")
    magic, version, algo_id, count = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != _MAGIC:
        raise ValueError(f"Invalid hash-pin file '{src}': expected magic {_MAGIC!r}, got {magic!r}.")
    if version != _VERSION:
        raise ValueError(f"Unsupported hash-pin file version {version} in '{src}' (expected {_VERSION}).")
    if algo_id not in _ALGO_NAMES:
        raise ValueError(f"Unsupported hash algorithm id {algo_id} in '{src}'.")
    expected_size = _HEADER_STRUCT.size + count * _HASH_BYTES
    if len(raw) != expected_size:
        raise ValueError(
            f"Corrupted hash-pin file '{src}': expected {expected_size} bytes for {count} hashes, got {len(raw)}."
        )
    if expected_algo_id is not None and algo_id != expected_algo_id:
        raise ValueError(
            f"Hash algorithm mismatch in '{src}': file uses '{_ALGO_NAMES[algo_id]}', "
            f"but the active runtime backend uses '{_ALGO_NAMES[expected_algo_id]}'."
        )
    out: list[int] = []
    offset = _HEADER_STRUCT.size
    for _ in range(count):
        out.append(int.from_bytes(raw[offset : offset + _HASH_BYTES], "little", signed=False))
        offset += _HASH_BYTES
    return out, algo_id


class HashPinFilter:
    """Thread-safe 128-bit document pin filter for hash-disjoint streaming splits.

    Uses `StreamDeduplicator.compute_hash_128` (XXH3-128 with the native Rust extension, or
    BLAKE2b-128 in the pure-Python fallback). Use directly as
    `DataPipeline(..., filter_fn=pin_filter)` in two modes:
    - `mode="record"`: accepts unseen documents (excluding `exclude_hashes` / `exclude_path`)
      up to `max_docs`, recording each accepted document's 128-bit hash in memory so it can
      be saved as a 16-byte-per-document binary manifest (`save()`).
    - `mode="replay"`: loaded via `HashPinFilter.load(path)`, accepts only documents whose
      128-bit hash is present in the pinned manifest, reproducing the same pinned document set
      across runs without storing preprocessed memmaps on disk (assuming the same backend hash).
    """

    def __init__(
        self,
        *,
        mode: Literal["record", "replay"] = "record",
        max_docs: int | None = None,
        pinned_hashes: Iterable[int] | None = None,
        exclude_hashes: Iterable[int] | HashPinFilter | None = None,
        exclude_path: str | Path | None = None,
        deduplicate: bool = True,
        path: str | Path | None = None,
    ) -> None:
        if mode not in ("record", "replay"):
            raise ValueError(f"mode must be 'record' or 'replay', got {mode!r}.")
        if mode == "replay" and max_docs is not None:
            raise ValueError("max_docs is only supported when mode='record'.")
        if max_docs is not None:
            if isinstance(max_docs, bool) or not isinstance(max_docs, int) or max_docs < 0:
                raise ValueError(f"max_docs must be a non-negative int or None, got {max_docs!r}.")

        self._lock = threading.RLock()
        self._mode: Literal["record", "replay"] = mode
        self._max_docs: int | None = max_docs
        self._deduplicate: bool = bool(deduplicate)
        self._path: Path | None = Path(path) if path is not None else None
        self._algo_id: int = _active_hash_algo_id()

        excluded: set[int] = set()
        if exclude_hashes is not None:
            if isinstance(exclude_hashes, HashPinFilter):
                excluded.update(exclude_hashes.hashes)
            else:
                excluded.update(_validate_u128(h, label="exclude_hashes") for h in exclude_hashes)
        if exclude_path is not None:
            ex_hashes, _ = _load_pin_file(exclude_path, expected_algo_id=self._algo_id)
            excluded.update(ex_hashes)
        self._excluded: frozenset[int] = frozenset(excluded)

        self._recorded_list: list[int] = []
        self._recorded_set: set[int] = set()
        self._target_list: tuple[int, ...] = ()
        self._target_set: frozenset[int] = frozenset()
        self._matched_set: set[int] = set()
        self._matched_total: int = 0

        if mode == "replay":
            if pinned_hashes is None:
                raise ValueError("pinned_hashes must be provided when mode='replay' (or use HashPinFilter.load()).")
            ordered: list[int] = []
            seen: set[int] = set()
            for h_raw in pinned_hashes:
                h = _validate_u128(h_raw, label="pinned_hashes")
                if h in self._excluded:
                    continue
                if self._deduplicate and h in seen:
                    continue
                seen.add(h)
                ordered.append(h)
            self._target_list = tuple(ordered)
            self._target_set = frozenset(seen)
        elif pinned_hashes is not None:
            for h_raw in pinned_hashes:
                if self._max_docs is not None and len(self._recorded_list) >= self._max_docs:
                    break
                h = _validate_u128(h_raw, label="pinned_hashes")
                if h in self._excluded:
                    continue
                if self._deduplicate and h in self._recorded_set:
                    continue
                self._recorded_set.add(h)
                self._recorded_list.append(h)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        exclude_hashes: Iterable[int] | HashPinFilter | None = None,
        exclude_path: str | Path | None = None,
        deduplicate: bool = True,
    ) -> HashPinFilter:
        """Load a saved binary hash-pin manifest in `'replay'` mode."""
        hashes, _ = _load_pin_file(path, expected_algo_id=_active_hash_algo_id())
        return cls(
            mode="replay",
            pinned_hashes=hashes,
            exclude_hashes=exclude_hashes,
            exclude_path=exclude_path,
            deduplicate=deduplicate,
            path=path,
        )

    @staticmethod
    def compute_hash(text: str | bytes) -> int:
        """Compute the 128-bit document hash (XXH3-128 via Rust, or BLAKE2b-128 in pure-Python fallback)."""
        return StreamDeduplicator.compute_hash_128(text)

    @property
    def hash_algorithm(self) -> str:
        """Active 128-bit hash algorithm name (`'xxh3_128'` or `'blake2b_128'`)."""
        return _ALGO_NAMES[self._algo_id]

    @property
    def mode(self) -> Literal["record", "replay"]:
        return self._mode

    @property
    def hashes(self) -> tuple[int, ...]:
        """Return pinned or recorded 128-bit hashes in deterministic order."""
        with self._lock:
            return self._target_list if self._mode == "replay" else tuple(self._recorded_list)

    @property
    def expected_count(self) -> int:
        """Number of target hashes in replay mode (or recorded count in record mode)."""
        with self._lock:
            return len(self._target_list) if self._mode == "replay" else len(self._recorded_list)

    @property
    def matched_count(self) -> int:
        """Number of accepted documents so far."""
        with self._lock:
            if self._mode == "replay":
                return len(self._matched_set) if self._deduplicate else self._matched_total
            return len(self._recorded_list)

    @property
    def missing_count(self) -> int:
        """Number of distinct pinned hashes not yet observed in replay mode (0 in record mode)."""
        with self._lock:
            if self._mode != "replay":
                return 0
            return len(self._target_set) - len(self._matched_set)

    @property
    def is_complete(self) -> bool:
        """True when all pinned hashes have been matched (replay) or `max_docs` reached (record)."""
        with self._lock:
            if self._mode == "replay":
                return len(self._matched_set) == len(self._target_set)
            if self._max_docs is None:
                return False
            return len(self._recorded_list) >= self._max_docs

    def reset_replay(self) -> None:
        """Reset matched-document tracking before starting a new replay epoch."""
        with self._lock:
            self._matched_set.clear()
            self._matched_total = 0

    def __len__(self) -> int:
        return self.expected_count

    def __iter__(self) -> Iterator[int]:
        return iter(self.hashes)

    def __contains__(self, item: object) -> bool:
        with self._lock:
            if isinstance(item, bool):
                return False
            h = self.compute_hash(item) if isinstance(item, (str, bytes)) else item
            if not isinstance(h, int):
                return False
            return h in (self._target_set if self._mode == "replay" else self._recorded_set)

    def _peek_accept(
        self,
        text: str,
        *,
        pending_hashes: Mapping[int, int] | set[int] | None = None,
        pending_count: int = 0,
    ) -> tuple[bool, int]:
        """Read-only acceptance check for deferred DataPipeline staging before consumer yield."""
        h = self.compute_hash(text)
        with self._lock:
            if h in self._excluded:
                return False, h
            if self._mode == "replay":
                if h not in self._target_set:
                    return False, h
                if self._deduplicate and (h in self._matched_set or (pending_hashes is not None and h in pending_hashes)):
                    return False, h
                return True, h
            if self._max_docs is not None and (len(self._recorded_list) + pending_count) >= self._max_docs:
                return False, h
            if self._deduplicate and (h in self._recorded_set or (pending_hashes is not None and h in pending_hashes)):
                return False, h
            return True, h

    def _accept_locked(self, h: int) -> bool:
        """Apply acceptance and mutate internal state while `self._lock` is held."""
        if h in self._excluded:
            return False
        if self._mode == "replay":
            if h not in self._target_set:
                return False
            if self._deduplicate and h in self._matched_set:
                return False
            self._matched_set.add(h)
            self._matched_total += 1
            return True
        if self._max_docs is not None and len(self._recorded_list) >= self._max_docs:
            return False
        if self._deduplicate and h in self._recorded_set:
            return False
        self._recorded_set.add(h)
        self._recorded_list.append(h)
        return True

    def _commit_hash(self, h: int) -> None:
        """Commit an accepted document hash when the consumer actually receives its batch."""
        with self._lock:
            self._accept_locked(h)

    def __call__(self, text: str) -> bool:
        """Filter callback compatible with `DataPipeline(..., filter_fn=pin_filter)`."""
        h = self.compute_hash(text)
        with self._lock:
            return self._accept_locked(h)

    def save(self, path: str | Path | None = None) -> Path:
        """Save the pinned 128-bit hashes to a binary manifest (`LMPN`) via `os.replace`."""
        target = Path(path) if path is not None else self._path
        if target is None:
            raise ValueError("No output path specified for HashPinFilter.save().")
        with self._lock:
            hashes = self._target_list if self._mode == "replay" else tuple(self._recorded_list)
            algo_id = self._algo_id
            target.parent.mkdir(parents=True, exist_ok=True)
            buf = bytearray(_HEADER_STRUCT.size + len(hashes) * _HASH_BYTES)
            _HEADER_STRUCT.pack_into(buf, 0, _MAGIC, _VERSION, algo_id, len(hashes))
            offset = _HEADER_STRUCT.size
            for h in hashes:
                buf[offset : offset + _HASH_BYTES] = int(h).to_bytes(_HASH_BYTES, "little", signed=False)
                offset += _HASH_BYTES
            tmp_path = target.with_name(
                f"{target.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
            )
            try:
                with open(tmp_path, "wb") as f:
                    f.write(buf)
                    f.flush()
                    os.fsync(f.fileno())
                for attempt in range(5):
                    try:
                        os.replace(tmp_path, target)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.005 * (attempt + 1))
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
        return target


__all__ = ["HashPinFilter"]
