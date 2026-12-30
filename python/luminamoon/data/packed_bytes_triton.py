# pyright: reportInvalidTypeForm=false, reportCallIssue=false, reportOperatorIssue=false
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
    def _ascii_lower_swar_u32_kernel(
        src_u32_ptr,
        dst_u32_ptr,
        n_words,
        BLOCK_WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
        mask = offs < n_words
        w = tl.load(src_u32_ptr + offs, mask=mask, other=0).to(tl.uint32)
        # Branchless SWAR across 4 bytes simultaneously:
        # For each byte b in [0..255]:
        #   high_bit = b & 0x80 (0 for ASCII)
        #   lo = b & 0x7F
        #   ge_A = (lo + 63) & 0x80  -> 0x80 iff lo >= 65 ('A')
        #   gt_Z = (lo + 37) & 0x80  -> 0x80 iff lo >= 91 ('Z'+1), max lo+37 = 164 < 256 (no lane carry)
        #   is_upper = ge_A & (~gt_Z) & (~high_bit) -> 0x80 iff 'A' <= b <= 'Z'
        #   out = w | (is_upper >> 2)  (sets bit 0x20 = +32)
        high_bit = w & 0x80808080
        lo = w & 0x7F7F7F7F
        ge_a = (lo + 0x3F3F3F3F) & 0x80808080
        gt_z = (lo + 0x25252525) & 0x80808080
        is_upper = ge_a & (~gt_z) & (~high_bit)
        out = w | (is_upper >> 2)
        tl.store(dst_u32_ptr + offs, out, mask=mask)

    @triton.jit
    def _ascii_lower_u8_kernel(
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
    def _any_non_ascii_u32_kernel(
        src_u32_ptr,
        flag_ptr,
        n_words,
        BLOCK_WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
        mask = offs < n_words
        w = tl.load(src_u32_ptr + offs, mask=mask, other=0).to(tl.uint32)
        has_high = (w & 0x80808080) != 0
        if tl.sum(has_high.to(tl.int32), axis=0) > 0:
            tl.store(flag_ptr, 1)

    @triton.jit
    def _byte_histogram_kernel(
        src_ptr,
        out_ptr,
        n_bytes,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_bytes
        x = tl.load(src_ptr + offs, mask=mask, other=0).to(tl.int32)
        hist = tl.histogram(x, 256, mask=mask).to(tl.int32)
        bins = tl.arange(0, 256)
        tl.atomic_add(out_ptr + bins, hist)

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
        seed_lo,
        seed_hi,
        BLOCK_SEQS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_SEQS + tl.arange(0, BLOCK_SEQS)
        row_mask = rows < num_seqs
        starts = tl.load(offsets_ptr + rows, mask=row_mask, other=0).to(tl.int64)
        ends = tl.load(offsets_ptr + rows + 1, mask=row_mask, other=0).to(tl.int64)
        lens = ends - starts
        max_len = tl.max(lens, axis=0)

        seed_u64 = (seed_hi.to(tl.uint64) << 32) | seed_lo.to(tl.uint64)
        basis_u64 = (tl.full([BLOCK_SEQS], 0xCBF29CE4, dtype=tl.uint64) << 32) | tl.full(
            [BLOCK_SEQS], 0x84222325, dtype=tl.uint64
        )
        prime_u64 = (tl.full([BLOCK_SEQS], 0x00000100, dtype=tl.uint64) << 32) | tl.full(
            [BLOCK_SEQS], 0x000001B3, dtype=tl.uint64
        )
        h = basis_u64 ^ seed_u64

        i = tl.zeros((), dtype=tl.int64)
        while i < max_len:
            active = row_mask & (i < lens)
            b = tl.load(payload_ptr + starts + i, mask=active, other=0).to(tl.uint64)
            next_h = (h ^ b) * prime_u64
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
    n_words = n_bytes // 4
    aligned_bytes = n_words * 4
    if n_words > 0 and (int(payload.data_ptr()) % 4 == 0) and (int(out.data_ptr()) % 4 == 0):
        src_u32 = payload[:aligned_bytes].view(torch.int32)
        dst_u32 = out[:aligned_bytes].view(torch.int32)
        block_words = 1024
        grid = ((n_words + block_words - 1) // block_words,)
        _ascii_lower_swar_u32_kernel[grid](src_u32, dst_u32, n_words, BLOCK_WORDS=block_words, num_warps=4)  # type: ignore[misc]
        tail = n_bytes - aligned_bytes
        if tail > 0:
            _ascii_lower_u8_kernel[(1,)](payload[aligned_bytes:], out[aligned_bytes:], tail, BLOCK_SIZE=32, num_warps=1)  # type: ignore[misc]
        return out

    block_size = 4096
    grid = ((n_bytes + block_size - 1) // block_size,)
    _ascii_lower_u8_kernel[grid](payload, out, n_bytes, BLOCK_SIZE=block_size, num_warps=8)  # type: ignore[misc]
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
    seed_lo = seed_u64 & 0xFFFF_FFFF
    seed_hi = (seed_u64 >> 32) & 0xFFFF_FFFF
    _hash64_fnv1a_kernel[grid](  # type: ignore[misc]
        offsets,
        payload,
        out,
        num_seqs,
        seed_lo,
        seed_hi,
        BLOCK_SEQS=block_seqs,
        num_warps=4,
    )
    return out


def triton_is_ascii(offsets: Any, payload: Any, num_seqs: int) -> Any:
    import torch

    if num_seqs == 0:
        return torch.empty((0,), dtype=torch.bool, device=payload.device)
    n_bytes = int(payload.numel())
    if n_bytes == 0:
        return torch.ones((num_seqs,), dtype=torch.bool, device=payload.device)
    n_words = n_bytes // 4
    aligned_bytes = n_words * 4
    if n_words >= 4096 and (int(payload.data_ptr()) % 4 == 0):
        flag = torch.zeros((1,), dtype=torch.int32, device=payload.device)
        src_u32 = payload[:aligned_bytes].view(torch.int32)
        block_words = 2048
        grid = ((n_words + block_words - 1) // block_words,)
        _any_non_ascii_u32_kernel[grid](src_u32, flag, n_words, BLOCK_WORDS=block_words, num_warps=4)  # type: ignore[misc]
        tail_ok = True if aligned_bytes == n_bytes else bool((payload[aligned_bytes:] < 128).all().item())
        if tail_ok and int(flag.item()) == 0:
            return torch.ones((num_seqs,), dtype=torch.bool, device=payload.device)

    out_i8 = torch.empty((num_seqs,), dtype=torch.int8, device=payload.device)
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


def triton_byte_histogram(payload: Any) -> Any:
    import torch

    n_bytes = int(payload.numel())
    if n_bytes == 0:
        return torch.zeros((256,), dtype=torch.int64, device=payload.device)
    out_i32 = torch.zeros((256,), dtype=torch.int32, device=payload.device)
    block_size = 8192
    grid = ((n_bytes + block_size - 1) // block_size,)
    _byte_histogram_kernel[grid](payload, out_i32, n_bytes, BLOCK_SIZE=block_size, num_warps=8)  # type: ignore[misc]
    return out_i32.to(torch.int64)


__all__ = [
    "FNV1A_OFFSET_BASIS_U64",
    "FNV1A_PRIME_U64",
    "HAS_TRITON",
    "can_use_triton",
    "triton_ascii_lower",
    "triton_byte_histogram",
    "triton_hash64",
    "triton_is_ascii",
    "triton_pack_from_dense",
    "triton_unpack_to_dense",
]
