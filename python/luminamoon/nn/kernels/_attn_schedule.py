"""LPT causal tile ordering and GQA head-grouping CTA swizzle for Flash-RaAttention."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Tuple

from ._base import HAS_TRITON, tl, triton

ATTN_LPT_SWIZZLE_TILES = 4


def swizzle_gqa_lpt_pid_py(
    pid_0: int,
    pid_1: int,
    num_pid_0: int,
    num_pid_1: int,
    group_size: int,
    *,
    reverse_tile: bool,
    swizzle_tiles: int = ATTN_LPT_SWIZZLE_TILES,
) -> Tuple[int, int]:
    """Reference integer bijection mapping 2D grid `(pid_0, pid_1)` to `(bh_q, tile_idx)`.

    Preserves longest-processing-time (LPT) wave order across super-tiles of `swizzle_tiles`
    sequence blocks while grouping up to `group_size * swizzle_tiles` contiguous CTAs per
    `(b, h_kv)` head to improve L2 cache reuse of shared K/V tiles (forward, dQ, and across
    query heads in dK/dV) and per-head Q/dO tiles (across adjacent key/value tiles in dK/dV).
    """
    if num_pid_0 <= 0 or num_pid_1 <= 0 or group_size <= 0 or swizzle_tiles <= 0:
        raise ValueError("Grid dimensions, group_size, and swizzle_tiles must be positive.")
    if num_pid_0 % group_size != 0:
        raise ValueError(f"num_pid_0 ({num_pid_0}) must be divisible by group_size ({group_size}).")
    if not (0 <= pid_0 < num_pid_0) or not (0 <= pid_1 < num_pid_1):
        raise ValueError("Program IDs out of grid bounds.")

    linear = pid_1 * num_pid_0 + pid_0
    group_span = num_pid_0 * swizzle_tiles
    tile_group_id = linear // group_span
    first_tile = tile_group_id * swizzle_tiles
    group_size_t = min(swizzle_tiles, num_pid_1 - first_tile)
    in_group = linear - tile_group_id * group_span

    kv_block = group_size * group_size_t
    kv_id = in_group // kv_block
    rem_kv = in_group - kv_id * kv_block
    local_t = rem_kv // group_size
    local_g = rem_kv - local_t * group_size

    bh_q = kv_id * group_size + local_g
    tile_ord = first_tile + local_t
    tile_idx = (num_pid_1 - 1 - tile_ord) if reverse_tile else tile_ord
    return bh_q, tile_idx


if TYPE_CHECKING:
    _swizzle_gqa_lpt_pid: Any = None
elif HAS_TRITON:

    @triton.jit
    def _swizzle_gqa_lpt_pid(
        GROUP_SIZE: tl.constexpr,
        REVERSE_TILE: tl.constexpr,
        SWIZZLE_TILES: tl.constexpr = 4,
    ):
        pid_0 = tl.program_id(0).to(tl.int64)
        pid_1 = tl.program_id(1).to(tl.int64)
        num_pid_0 = tl.num_programs(0).to(tl.int64)
        num_pid_1 = tl.num_programs(1).to(tl.int64)

        linear = pid_1 * num_pid_0 + pid_0
        group_span = num_pid_0 * SWIZZLE_TILES
        tile_group_id = linear // group_span
        first_tile = tile_group_id * SWIZZLE_TILES
        group_size_t = tl.minimum(SWIZZLE_TILES, num_pid_1 - first_tile)
        in_group = linear - tile_group_id * group_span

        kv_block = GROUP_SIZE * group_size_t
        kv_id = in_group // kv_block
        rem_kv = in_group - kv_id * kv_block
        local_t = rem_kv // GROUP_SIZE
        local_g = rem_kv - local_t * GROUP_SIZE

        bh_q = (kv_id * GROUP_SIZE + local_g).to(tl.int32)
        tile_ord = first_tile + local_t
        tile_idx = ((num_pid_1 - 1 - tile_ord) if REVERSE_TILE else tile_ord).to(tl.int32)
        return bh_q, tile_idx
else:
    _swizzle_gqa_lpt_pid = None


__all__ = ["ATTN_LPT_SWIZZLE_TILES", "swizzle_gqa_lpt_pid_py", "_swizzle_gqa_lpt_pid"]
