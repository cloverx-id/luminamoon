from __future__ import annotations

import secrets
from typing import Iterable, List, Optional

import numpy as np

from .._warnings import warn_experimental


def _gf2_rank(rows: List[int]) -> int:
    basis: List[int] = []
    for row in rows:
        v = row
        for b in basis:
            v = min(v, v ^ b)
        if v != 0:
            basis.append(v)
            basis.sort(reverse=True)
    return len(basis)


def _generate_full_rank_rows(num_bits: int, seed: Optional[int]) -> List[int]:
    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(64))
    for _ in range(1024):
        raw = [int(v) for v in rng.integers(1, (1 << 64) - 1, size=num_bits, dtype=np.uint64)]
        if _gf2_rank(raw) == num_bits:
            return raw
    raise RuntimeError(f"Failed to sample a full-rank {num_bits}x64 F2 matrix.")


class F2LinearHashPartitioner:
    """Experimental homomorphic F2-linear hash partitioner for parallel XOR/Hamming sharding.

    Satisfies ``h(x ^ y) == h(x) ^ h(y)`` using a full-rank dense random F2 matrix so
    constant-prefix keys stay balanced across shards.
    """

    def __init__(
        self,
        num_shards: int,
        *,
        seed: Optional[int] = None,
        warn: bool = True,
    ) -> None:
        warn_experimental("luminamoon.experimental.data.F2LinearHashPartitioner", warn=warn, stacklevel=3)
        if num_shards < 2 or (num_shards & (num_shards - 1)) != 0 or num_shards > (1 << 16):
            raise ValueError(f"num_shards must be a power of two in [2, 65536], got {num_shards}.")
        self.num_shards = int(num_shards)
        self.num_bits = self.num_shards.bit_length() - 1
        self._rows: List[int] = _generate_full_rank_rows(self.num_bits, seed)

    @property
    def matrix_rows(self) -> tuple[int, ...]:
        return tuple(self._rows)

    def partition_one(self, key: int) -> int:
        k = int(key) & 0xFFFFFFFFFFFFFFFF
        out = 0
        for bit_idx, row in enumerate(self._rows):
            if (k & row).bit_count() & 1:
                out |= 1 << bit_idx
        return out

    def partition_batch(self, keys: Iterable[int]) -> List[int]:
        return [self.partition_one(k) for k in keys]


__all__ = ["F2LinearHashPartitioner"]
