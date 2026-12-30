from __future__ import annotations

from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any


@dataclass(frozen=True)
class BucketMergeStats:
    """Summary counters produced when reducing partitioned cross-node hash buckets."""

    bucket_id: int
    total_seen: int
    unique_count: int
    duplicate_count: int
    validation_blocked: int


class PartitionedHashDeduplicator:
    """Radix-partitioned 64-bit hash deduplicator for large multi-node corpora.

    Splits 64-bit hashes (such as `PackedByteTensor.hash64()` or `LuneString.hash_all()`)
    into `num_buckets` (`2^k`) compact binary bucket files using `hash & (num_buckets - 1)`.
    Each worker node writes its own shard files per batch without holding the full corpus
    in memory; a subsequent per-bucket reduce pass merges all nodes with bounded memory
    and optional held-out validation lock-out.
    """

    def __init__(self, num_buckets: int = 64) -> None:
        if num_buckets < 1 or (num_buckets & (num_buckets - 1)) != 0:
            raise ValueError(f"num_buckets must be a positive power of two, got {num_buckets}")
        self.num_buckets = int(num_buckets)
        self._mask = self.num_buckets - 1

    @staticmethod
    def _normalize_u64_hashes(hashes: Iterable[int] | Any) -> list[int]:
        raw: Any = hashes
        if hasattr(raw, "detach"):
            raw = raw.detach().cpu().tolist()
        elif hasattr(raw, "tolist"):
            raw = raw.tolist()
        return [int(h) & 0xFFFF_FFFF_FFFF_FFFF for h in raw]

    def write_node_buckets(
        self,
        hashes: Iterable[int] | Any,
        output_dir: str | Path,
        *,
        node_id: int = 0,
    ) -> list[Path]:
        """Partitions `hashes` from one node into `num_buckets` little-endian `uint64` files."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        buckets: list[array[int]] = [array("Q") for _ in range(self.num_buckets)]
        for h in self._normalize_u64_hashes(hashes):
            buckets[h & self._mask].append(h)

        written: list[Path] = []
        for b_id, buf in enumerate(buckets):
            path = out_root / f"bucket_{b_id:04d}_node_{int(node_id):04d}.hset"
            raw = buf.tobytes()
            if struct.pack("<Q", 1) != array("Q", [1]).tobytes():
                buf.byteswap()
                raw = buf.tobytes()
            with path.open("ab") as fh:
                fh.write(raw)
            written.append(path)
        return written

    @staticmethod
    def load_bucket_file(path: str | Path) -> list[int]:
        """Loads little-endian `uint64` hashes from a `.hset` bucket file."""
        raw = Path(path).read_bytes()
        if len(raw) % 8 != 0:
            raise ValueError(f"Corrupted .hset file {path}: byte length {len(raw)} is not a multiple of 8")
        buf = array("Q")
        buf.frombytes(raw)
        if struct.pack("<Q", 1) != array("Q", [1]).tobytes():
            buf.byteswap()
        return list(buf)

    @staticmethod
    def save_sorted_hashes(hashes: Sequence[int], path: str | Path) -> Path:
        """Writes sorted unique `uint64` hashes atomically to `path`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        buf = array("Q", (int(h) & 0xFFFF_FFFF_FFFF_FFFF for h in hashes))
        if struct.pack("<Q", 1) != array("Q", [1]).tobytes():
            buf.byteswap()
        tmp.write_bytes(buf.tobytes())
        tmp.replace(target)
        return target

    def reduce_bucket(
        self,
        bucket_id: int,
        node_files: Sequence[str | Path],
        output_path: str | Path,
        *,
        locked_validation_hashes: Iterable[int] | None = None,
    ) -> BucketMergeStats:
        """Merges all node files for `bucket_id` into one sorted unique `.hset` file.

        Any hash present in `locked_validation_hashes` is excluded from the emitted training
        set so held-out validation records never leak across nodes.
        """
        if not (0 <= bucket_id < self.num_buckets):
            raise ValueError(f"bucket_id {bucket_id} out of range [0, {self.num_buckets})")

        val_set: set[int] = set()
        if locked_validation_hashes is not None:
            for h in self._normalize_u64_hashes(locked_validation_hashes):
                if (h & self._mask) == bucket_id:
                    val_set.add(h)

        seen: set[int] = set()
        total_seen = 0
        validation_blocked = 0
        for fpath in node_files:
            for h in self.load_bucket_file(fpath):
                total_seen += 1
                if h in val_set:
                    validation_blocked += 1
                    continue
                seen.add(h)

        sorted_unique = sorted(seen)
        self.save_sorted_hashes(sorted_unique, output_path)
        unique_count = len(sorted_unique)
        duplicate_count = total_seen - unique_count - validation_blocked
        return BucketMergeStats(
            bucket_id=bucket_id,
            total_seen=total_seen,
            unique_count=unique_count,
            duplicate_count=duplicate_count,
            validation_blocked=validation_blocked,
        )

    @staticmethod
    def filter_unique_mask(
        hashes: Iterable[int] | Any,
        seen_hashes: set[int] | Sequence[int],
    ) -> list[bool]:
        """Returns a boolean keep-mask marking hashes not already present in `seen_hashes`.

        Copies `seen_hashes` internally so caller-owned sets are never mutated in place.
        """
        seen_set = set(seen_hashes)
        out: list[bool] = []
        for h in PartitionedHashDeduplicator._normalize_u64_hashes(hashes):
            if h in seen_set:
                out.append(False)
            else:
                seen_set.add(h)
                out.append(True)
        return out


__all__ = [
    "BucketMergeStats",
    "PartitionedHashDeduplicator",
]
