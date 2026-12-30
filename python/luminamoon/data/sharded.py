from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import urllib.parse
import urllib.request


@dataclass(frozen=True)
class ShardDescriptor:
    """Metadata describing one dataset shard on local storage or remote object storage."""

    uri: str
    num_blocks: int
    total_rows: int = 0
    byte_size: int = 0
    sha256: str = ""

    def __post_init__(self) -> None:
        if not self.uri:
            raise ValueError("ShardDescriptor.uri must be non-empty")
        if self.num_blocks < 0:
            raise ValueError(f"num_blocks must be >= 0, got {self.num_blocks}")
        if self.total_rows < 0 or self.byte_size < 0:
            raise ValueError("total_rows and byte_size must be >= 0")


class FeistelPermuter:
    """O(1)-memory bijective permutation over `0..size-1` using a 4-round Feistel network.

    Allows deterministic global shuffling of millions of blocks across large corpora
    without materializing an `O(N)` index array in host RAM.
    """

    def __init__(self, size: int, seed: int = 0, epoch: int = 0) -> None:
        if size < 0:
            raise ValueError(f"size must be >= 0, got {size}")
        self.size = int(size)
        self.seed = int(seed) & 0xFFFF_FFFF_FFFF_FFFF
        self.epoch = int(epoch) & 0xFFFF_FFFF_FFFF_FFFF
        if self.size <= 1:
            self._half_bits = 0
            self._half_mask = 0
        else:
            total_bits = max(2, (self.size - 1).bit_length())
            if total_bits % 2 == 1:
                total_bits += 1
            self._half_bits = total_bits // 2
            self._half_mask = (1 << self._half_bits) - 1
        self._round_keys = tuple(
            self._splitmix64(self.seed ^ (self.epoch * 0x9E37_79B9_7F4A_7C15) ^ (r * 0xBF58_476D_1CE4_E5B9))
            for r in range(4)
        )

    @staticmethod
    def _splitmix64(x: int) -> int:
        z = (x + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
        return (z ^ (z >> 31)) & 0xFFFF_FFFF_FFFF_FFFF

    def _feistel_step(self, value: int) -> int:
        left = (value >> self._half_bits) & self._half_mask
        right = value & self._half_mask
        for key in self._round_keys:
            f = self._splitmix64(right ^ key) & self._half_mask
            left, right = right, left ^ f
        return (left << self._half_bits) | right

    def permute(self, index: int) -> int:
        """Maps `index` in `[0, size)` bijectively to a permuted index in `[0, size)`."""
        if index < 0 or index >= self.size:
            raise IndexError(f"index {index} out of range for size {self.size}")
        if self.size <= 1:
            return 0
        x = index
        # Cycle-walking preserves a bijection for non-power-of-two sizes.
        while True:
            x = self._feistel_step(x)
            if x < self.size:
                return x


class DistributedShardPlanner:
    """Deterministic multi-node, multi-worker block scheduler with resumable checkpoints.

    Partitions global `(shard_idx, block_idx)` work items across `(rank, world_size)` and
    `(worker_id, num_workers)` with optional O(1)-memory global Feistel shuffling.
    """

    def __init__(
        self,
        shards: list[ShardDescriptor],
        *,
        rank: int = 0,
        world_size: int = 1,
        worker_id: int = 0,
        num_workers: int = 1,
        seed: int = 0,
        epoch: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"invalid rank={rank} for world_size={world_size}")
        if num_workers < 1 or not (0 <= worker_id < num_workers):
            raise ValueError(f"invalid worker_id={worker_id} for num_workers={num_workers}")

        self.shards = list(shards)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.worker_id = int(worker_id)
        self.num_workers = int(num_workers)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

        self._prefix_blocks: list[int] = [0]
        for shard in self.shards:
            self._prefix_blocks.append(self._prefix_blocks[-1] + shard.num_blocks)
        self.total_blocks = self._prefix_blocks[-1]

        self._total_slots = self.world_size * self.num_workers
        self._slot_id = self.rank * self.num_workers + self.worker_id
        self._permuter = FeistelPermuter(self.total_blocks, seed=self.seed, epoch=self.epoch)
        self._cursor = 0

    def _effective_blocks(self) -> int:
        if self.drop_last and self._total_slots > 0:
            return (self.total_blocks // self._total_slots) * self._total_slots
        return self.total_blocks

    def num_assigned_blocks(self) -> int:
        eff = self._effective_blocks()
        if self._slot_id >= eff:
            return 0
        return (eff - 1 - self._slot_id) // self._total_slots + 1

    def _locate_global_block(self, global_block_idx: int) -> tuple[ShardDescriptor, int, int]:
        # Binary search over cumulative block counts in O(log S).
        lo, hi = 0, len(self.shards) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._prefix_blocks[mid + 1] <= global_block_idx:
                lo = mid + 1
            else:
                hi = mid
        local_block = global_block_idx - self._prefix_blocks[lo]
        return self.shards[lo], lo, local_block

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._permuter = FeistelPermuter(self.total_blocks, seed=self.seed, epoch=self.epoch)
        self._cursor = 0

    def next_block(self) -> tuple[ShardDescriptor, int, int] | None:
        """Returns `(shard, shard_idx, local_block_idx)` for this worker, or `None` at epoch end."""
        assigned = self.num_assigned_blocks()
        if self._cursor >= assigned:
            return None
        global_pos = self._slot_id + self._cursor * self._total_slots
        self._cursor += 1
        target_block = self._permuter.permute(global_pos) if self.shuffle else global_pos
        return self._locate_global_block(target_block)

    def remaining_blocks(self) -> list[tuple[ShardDescriptor, int, int]]:
        out: list[tuple[ShardDescriptor, int, int]] = []
        while True:
            item = self.next_block()
            if item is None:
                break
            out.append(item)
        return out

    def state_dict(self) -> dict[str, int | bool]:
        """Returns a deterministic checkpoint dictionary for crash recovery."""
        return {
            "version": 1,
            "epoch": self.epoch,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
            "worker_id": self.worker_id,
            "num_workers": self.num_workers,
            "cursor": self._cursor,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restores planner state to resume remaining blocks after a crash."""
        if int(state.get("version", 0)) != 1:
            raise ValueError(f"Unsupported shard planner state version: {state.get('version')}")
        for field_name, current_val in (
            ("rank", self.rank),
            ("world_size", self.world_size),
            ("worker_id", self.worker_id),
            ("num_workers", self.num_workers),
        ):
            if field_name in state and int(state[field_name]) != current_val:
                raise ValueError(
                    f"Shard planner topology mismatch for '{field_name}': "
                    f"checkpoint has {state[field_name]}, planner has {current_val}."
                )
        self.epoch = int(state["epoch"])
        self.seed = int(state["seed"])
        if "shuffle" in state:
            self.shuffle = bool(state["shuffle"])
        if "drop_last" in state:
            self.drop_last = bool(state["drop_last"])
        self._permuter = FeistelPermuter(self.total_blocks, seed=self.seed, epoch=self.epoch)
        cursor = int(state["cursor"])
        if cursor < 0 or cursor > self.num_assigned_blocks():
            raise ValueError(
                f"Saved cursor {cursor} out of range for assigned blocks ({self.num_assigned_blocks()})"
            )
        self._cursor = cursor


class RemoteRangeReader:
    """Range-read byte source for local files, HTTP/HTTPS URLs, and optional cloud filesystems.

    Supports POSIX/Lustre paths and HTTP `Range:` requests using only the Python standard library.
    For `s3://`, `gs://`, `r2://`, or `abfs://` URIs, delegates to `fsspec` when installed.
    """

    def __init__(self, uri: str, *, timeout: float = 30.0, storage_options: dict[str, Any] | None = None) -> None:
        self.uri = str(uri)
        self.timeout = float(timeout)
        self._storage_options = dict(storage_options) if storage_options else {}
        self._fs_file: Any = None

    def read_range(self, offset: int, length: int) -> bytes:
        """Reads `[offset, offset + length)` bytes without downloading the entire shard."""
        if offset < 0 or length < 0:
            raise ValueError(f"offset ({offset}) and length ({length}) must be >= 0")
        if length == 0:
            return b""

        if self.uri.startswith(("http://", "https://")):
            end_inclusive = offset + length - 1
            req = urllib.request.Request(
                self.uri,
                headers={"Range": f"bytes={offset}-{end_inclusive}"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", None)
                if status is None and hasattr(resp, "getcode"):
                    status = resp.getcode()
                if status != 206 and not (status == 200 and offset == 0):
                    raise IOError(
                        f"HTTP server for {self.uri} did not honor Range request "
                        f"(status={status}, offset={offset}, length={length})"
                    )
                # Read at most length + 1 bytes so servers ignoring Range cannot cause unbounded reads.
                data = resp.read(length + 1)
            if len(data) != length:
                raise IOError(
                    f"Unexpected HTTP range read from {self.uri}: expected {length} bytes, got {len(data)}"
                )
            return data

        if "://" in self.uri and not self.uri.startswith("file://"):
            try:
                import fsspec  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    f"fsspec is required to range-read '{self.uri}'. Install it via `pip install fsspec`."
                ) from exc
            if self._fs_file is None:
                open_file: Any = fsspec.open(self.uri, mode="rb", **self._storage_options)
                self._fs_file = open_file.open()
            self._fs_file.seek(offset)
            data = self._fs_file.read(length)
            if len(data) != length:
                raise IOError(f"Short remote read from {self.uri}: expected {length} bytes, got {len(data)}")
            return bytes(data)

        if self.uri.startswith("file://"):
            parsed = urllib.parse.urlparse(self.uri)
            raw_path = (
                f"//{parsed.netloc}{parsed.path}"
                if parsed.netloc and parsed.netloc != "localhost"
                else parsed.path
            )
            local_path = Path(urllib.request.url2pathname(raw_path))
        else:
            local_path = Path(self.uri)
        with local_path.open("rb") as fh:
            fh.seek(offset)
            data = fh.read(length)
        if len(data) != length:
            raise IOError(f"Short local read from {local_path}: expected {length} bytes, got {len(data)}")
        return data

    def close(self) -> None:
        if self._fs_file is not None:
            self._fs_file.close()
            self._fs_file = None

    def __enter__(self) -> RemoteRangeReader:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


__all__ = [
    "DistributedShardPlanner",
    "FeistelPermuter",
    "RemoteRangeReader",
    "ShardDescriptor",
]
