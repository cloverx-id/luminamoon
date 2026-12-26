# pyright: reportInvalidTypeForm=false, reportCallIssue=false
from __future__ import annotations

from typing import Any

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


FNV1A_OFFSET_BASIS_U64 = 0xCBF29CE484222325
FNV1A_PRIME_U64 = 0x00000100000001B3


if HAS_TRITON:

    @triton.jit
    def _ascii_lower_kernel(
        src_ptr,
        dst_ptr,
        n_bytes,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_bytes
        x = tl.load(src_ptr + offs, mask=mask, other=0).to(tl.uint8)
        is_upper = (x >= 65) & (x <= 90)
        out = tl.where(is_upper, x + 32, x)
        tl.store(dst_ptr + offs, out, mask=mask)

    @triton.jit
    def _unpack_to_dense_kernel(
        offsets_ptr,
        payload_ptr,
        out_ptr,
        num_seqs,
        max_len,
        pad_val,
        BLOCK_LEN: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_tile = tl.program_id(1)
        if row >= num_seqs:
            return
        start = tl.load(offsets_ptr + row).to(tl.int64)
        end = tl.load(offsets_ptr + row + 1).to(tl.int64)
        seq_len = end - start
        cols = col_tile * BLOCK_LEN + tl.arange(0, BLOCK_LEN)
        in_out = cols < max_len
        in_seq = (cols < seq_len) & in_out
        vals = tl.load(payload_ptr + start + cols, mask=in_seq, other=pad_val).to(tl.uint8)
        tl.store(out_ptr + row.to(tl.int64) * max_len + cols, vals, mask=in_out)

    @triton.jit
    def _pack_from_dense_kernel(
        dense_ptr,
        offsets_ptr,
        payload_ptr,
        num_seqs,
        dense_stride_row,
        BLOCK_LEN: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_tile = tl.program_id(1)
        if row >= num_seqs:
            return
        start = tl.load(offsets_ptr + row).to(tl.int64)
        end = tl.load(offsets_ptr + row + 1).to(tl.int64)
        seq_len = end - start
        cols = col_tile * BLOCK_LEN + tl.arange(0, BLOCK_LEN)
        in_seq = cols < seq_len
        vals = tl.load(
            dense_ptr + row.to(tl.int64) * dense_stride_row + cols,
            mask=in_seq,
            other=0,
        ).to(tl.uint8)
        tl.store(payload_ptr + start + cols, vals, mask=in_seq)

    @triton.jit
    def _hash64_fnv1a_kernel(
        offsets_ptr,
        payload_ptr,
        out_ptr,
        num_seqs,
        seed_u64,
        BLOCK_SEQS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_SEQS + tl.arange(0, BLOCK_SEQS)
        row_mask = rows < num_seqs
        starts = tl.load(offsets_ptr + rows, mask=row_mask, other=0).to(tl.int64)
        ends = tl.load(offsets_ptr + rows + 1, mask=row_mask, other=0).to(tl.int64)
        lens = ends - starts
        max_len = tl.max(lens, axis=0)

        basis = tl.full([BLOCK_SEQS], FNV1A_OFFSET_BASIS_U64, dtype=tl.uint64)
        prime = tl.full([BLOCK_SEQS], FNV1A_PRIME_U64, dtype=tl.uint64)
        h = basis ^ seed_u64.to(tl.uint64)

        i = tl.zeros((), dtype=tl.int64)
        while i < max_len:
            active = row_mask & (i < lens)
            b = tl.load(payload_ptr + starts + i, mask=active, other=0).to(tl.uint64)
            next_h = (h ^ b) * prime
            h = tl.where(active, next_h, h)
            i += 1

        tl.store(out_ptr + rows, h.to(tl.int64), mask=row_mask)

    @triton.jit
    def _is_ascii_kernel(
        offsets_ptr,
        payload_ptr,
        out_ptr,
        num_seqs,
        BLOCK_SEQS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_SEQS + tl.arange(0, BLOCK_SEQS)
        row_mask = rows < num_seqs
        starts = tl.load(offsets_ptr + rows, mask=row_mask, other=0).to(tl.int64)
        ends = tl.load(offsets_ptr + rows + 1, mask=row_mask, other=0).to(tl.int64)
        lens = ends - starts
        max_len = tl.max(lens, axis=0)

        all_ascii = tl.full([BLOCK_SEQS], 1, dtype=tl.int8)
        i = tl.zeros((), dtype=tl.int64)
        while i < max_len:
            active = row_mask & (i < lens)
            b = tl.load(payload_ptr + starts + i, mask=active, other=0).to(tl.uint8)
            non_ascii = active & (b >= 128)
            all_ascii = tl.where(non_ascii, 0, all_ascii)
            i += 1

        tl.store(out_ptr + rows, all_ascii, mask=row_mask)


def can_use_triton(tensor: Any) -> bool:
    return HAS_TRITON and bool(getattr(tensor, "is_cuda", False))


def triton_ascii_lower(payload: Any) -> Any:
    import torch

    n_bytes = int(payload.numel())
    out = torch.empty_like(payload)
    if n_bytes == 0:
        return out
    block_size = 4096
    grid = ((n_bytes + block_size - 1) // block_size,)
    _ascii_lower_kernel[grid](payload, out, n_bytes, BLOCK_SIZE=block_size, num_warps=8)  # type: ignore[misc]
    return out


def triton_unpack_to_dense(
    offsets: Any,
    payload: Any,
    num_seqs: int,
    max_len: int,
    pad_value: int,
) -> Any:
    import torch

    out = torch.empty((num_seqs, max_len), dtype=torch.uint8, device=payload.device)
    if num_seqs == 0 or max_len == 0:
        return out
    block_len = 1024 if max_len >= 1024 else 256
    grid = (num_seqs, (max_len + block_len - 1) // block_len)
    _unpack_to_dense_kernel[grid](  # type: ignore[misc]
        offsets,
        payload,
        out,
        num_seqs,
        max_len,
        int(pad_value) & 0xFF,
        BLOCK_LEN=block_len,
        num_warps=4,
    )
    return out


def triton_pack_from_dense(
    dense: Any,
    offsets: Any,
    total_bytes: int,
) -> Any:
    import torch

    num_seqs, max_len = int(dense.shape[0]), int(dense.shape[1])
    payload = torch.empty((total_bytes,), dtype=torch.uint8, device=dense.device)
    if num_seqs == 0 or total_bytes == 0:
        return payload
    block_len = 1024 if max_len >= 1024 else 256
    grid = (num_seqs, (max_len + block_len - 1) // block_len)
    _pack_from_dense_kernel[grid](  # type: ignore[misc]
        dense,
        offsets,
        payload,
        num_seqs,
        int(dense.stride(0)),
        BLOCK_LEN=block_len,
        num_warps=4,
    )
    return payload


def triton_hash64(offsets: Any, payload: Any, num_seqs: int, seed: int) -> Any:
    import torch

    out = torch.empty((num_seqs,), dtype=torch.int64, device=payload.device)
    if num_seqs == 0:
        return out
    block_seqs = 128
    grid = ((num_seqs + block_seqs - 1) // block_seqs,)
    seed_u64 = int(seed) & 0xFFFF_FFFF_FFFF_FFFF
    _hash64_fnv1a_kernel[grid](  # type: ignore[misc]
        offsets,
        payload,
        out,
        num_seqs,
        seed_u64,
        BLOCK_SEQS=block_seqs,
        num_warps=4,
    )
    return out


def triton_is_ascii(offsets: Any, payload: Any, num_seqs: int) -> Any:
    import torch

    out_i8 = torch.empty((num_seqs,), dtype=torch.int8, device=payload.device)
    if num_seqs == 0:
        return out_i8.to(torch.bool)
    block_seqs = 128
    grid = ((num_seqs + block_seqs - 1) // block_seqs,)
    _is_ascii_kernel[grid](  # type: ignore[misc]
        offsets,
        payload,
        out_i8,
        num_seqs,
        BLOCK_SEQS=block_seqs,
        num_warps=4,
    )
    return out_i8.to(torch.bool)


__all__ = [
    "FNV1A_OFFSET_BASIS_U64",
    "FNV1A_PRIME_U64",
    "HAS_TRITON",
    "can_use_triton",
    "triton_ascii_lower",
    "triton_hash64",
    "triton_is_ascii",
    "triton_pack_from_dense",
    "triton_unpack_to_dense",
]
