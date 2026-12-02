"""Shared E8M0/FP8/FP4 quantization grids and blockwise pack/unpack helpers."""

from __future__ import annotations

import threading
from typing import Dict, Tuple

import torch

# Exact FP4 E2M1 non-negative magnitudes (signed: 4-bit = 1 sign + 3 mag index).
_FP4_POS_LIST = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _build_fp8_e4m3_pos_list() -> list[float]:
    vals = [0.0]
    for m in range(1, 8):
        vals.append((2.0 ** -6) * (m / 8.0))
    for e in range(1, 16):
        for m in range(8):
            if e == 15 and m == 7:
                continue
            vals.append((2.0 ** (e - 7)) * (1.0 + m / 8.0))
    vals.sort()
    return vals


_FP8_POS_LIST = _build_fp8_e4m3_pos_list()
_GRID_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}
_GRID_CACHE_LOCK = threading.Lock()


def _get_grid(kind: str, device: torch.device) -> torch.Tensor:
    key = (kind, str(device))
    with _GRID_CACHE_LOCK:
        grid = _GRID_CACHE.get(key)
    if grid is None:
        src = _FP8_POS_LIST if kind == "fp8" else _FP4_POS_LIST
        created = torch.tensor(src, dtype=torch.float32, device=device)
        with _GRID_CACHE_LOCK:
            grid = _GRID_CACHE.setdefault(key, created)
    return grid


def pack_2x8_into_int16(lo_u8: torch.Tensor, hi_u8: torch.Tensor) -> torch.Tensor:
    """Slice-pack two 8-bit code tensors into one coalesced 16-bit (int16) buffer.

    Works on all CPUs and GPUs without native FP8 hardware support.
    """
    packed_i32 = (lo_u8.to(torch.int32) & 0xFF) | ((hi_u8.to(torch.int32) & 0xFF) << 8)
    return packed_i32.to(torch.int16)


def unpack_int16_to_2x8(packed_i16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack one 16-bit buffer back into two 8-bit code tensors ``(lo_u8, hi_u8)``."""
    u16 = packed_i16.to(torch.int32) & 0xFFFF
    lo = (u16 & 0xFF).to(torch.uint8)
    hi = ((u16 >> 8) & 0xFF).to(torch.uint8)
    return lo, hi


def _quantize_e8m0(
    x: torch.Tensor,
    grid: torch.Tensor,
    block_size: int,
    *,
    pack_nibbles: bool,
    stochastic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize a flat fp32 tensor into E8M0 block exponents + packed codes."""
    flat = x.reshape(-1)
    numel = int(flat.numel())
    pad = (-numel) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)

    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    max_grid = float(grid[-1].item())
    safe_max = torch.clamp(max_abs, min=1e-38)
    exp = torch.ceil(torch.log2(safe_max / max_grid)).clamp(-126.0, 127.0)
    exp_i8 = torch.where(max_abs > 0.0, exp, torch.zeros_like(exp)).to(torch.int8)
    scale = torch.where(max_abs > 0.0, torch.pow(2.0, exp_i8.to(torch.float32)), torch.ones_like(max_abs))

    scaled = blocks / scale
    neg = scaled < 0.0
    mag = scaled.abs().clamp(0.0, max_grid)

    idx_hi = torch.searchsorted(grid, mag, right=True).clamp(1, int(grid.numel()) - 1)
    idx_lo = idx_hi - 1
    lo = grid[idx_lo]
    hi = grid[idx_hi]
    frac = ((mag - lo) / (hi - lo).clamp(min=1e-38)).clamp(0.0, 1.0)

    if stochastic:
        u = torch.rand_like(frac)
        mag_idx = torch.where(u < frac, idx_hi, idx_lo)
    else:
        mag_idx = torch.where(frac >= 0.5, idx_hi, idx_lo)

    if pack_nibbles:
        # 4-bit code: bit 3 = sign, bits 0..2 = mag_idx (0..7), packed 2 codes per uint8.
        codes4 = (neg.to(torch.uint8) << 3) | mag_idx.to(torch.uint8)
        flat4 = codes4.reshape(-1)
        if flat4.numel() % 2 != 0:
            flat4 = torch.nn.functional.pad(flat4, (0, 1))
        packed = (flat4[0::2] & 0x0F) | ((flat4[1::2] & 0x0F) << 4)
        return packed, exp_i8.squeeze(-1), numel

    # 8-bit code: bit 7 = sign, bits 0..6 = mag_idx (0..126).
    codes8 = (neg.to(torch.uint8) << 7) | mag_idx.to(torch.uint8)
    return codes8.reshape(-1), exp_i8.squeeze(-1), numel


def _dequantize_e8m0(
    codes: torch.Tensor,
    exp_i8: torch.Tensor,
    numel: int,
    grid: torch.Tensor,
    block_size: int,
    *,
    pack_nibbles: bool,
) -> torch.Tensor:
    padded = ((numel + block_size - 1) // block_size) * block_size
    if pack_nibbles:
        lo_n = codes & 0x0F
        hi_n = (codes >> 4) & 0x0F
        unpacked = torch.stack((lo_n, hi_n), dim=-1).reshape(-1)[:padded]
        neg = (unpacked & 0x08) != 0
        mag_idx = (unpacked & 0x07).to(torch.long)
    else:
        unpacked = codes[:padded]
        neg = (unpacked & 0x80) != 0
        mag_idx = (unpacked & 0x7F).to(torch.long)

    mags = grid[mag_idx].reshape(-1, block_size)
    signs = torch.where(neg.reshape(-1, block_size), -1.0, 1.0)
    scales = torch.pow(2.0, exp_i8.to(torch.float32)).unsqueeze(-1)
    return (signs * mags * scales).reshape(-1)[:numel]


def _quantize_fp4_tile_mean(
    x: torch.Tensor,
    grid: torch.Tensor,
    block_size: int,
    tile_size: int,
    *,
    non_negative: bool,
    stochastic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    _ = non_negative
    flat = x.reshape(-1)
    numel = int(flat.numel())
    pad = (-numel) % tile_size
    if pad:
        flat_pad = torch.nn.functional.pad(flat, (0, pad))
        valid = torch.nn.functional.pad(
            torch.ones(numel, dtype=torch.float32, device=flat.device), (0, pad)
        ).reshape(-1, tile_size)
    else:
        flat_pad = flat
        valid = None
    tiles = flat_pad.reshape(-1, tile_size)
    if valid is not None:
        denom = valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        means = (tiles / denom).sum(dim=-1)
    else:
        means = (tiles / float(tile_size)).sum(dim=-1)
    res = (tiles - means.unsqueeze(-1)).reshape(-1)[:numel]
    packed, exp_i8, _ = _quantize_e8m0(res, grid, block_size, pack_nibbles=True, stochastic=stochastic)
    return packed, exp_i8, means.to(torch.float32), numel


def _dequantize_fp4_tile_mean(
    packed: torch.Tensor,
    exp_i8: torch.Tensor,
    means: torch.Tensor,
    numel: int,
    grid: torch.Tensor,
    block_size: int,
    tile_size: int,
    *,
    non_negative: bool,
) -> torch.Tensor:
    res = _dequantize_e8m0(packed, exp_i8, numel, grid, block_size, pack_nibbles=True)
    pad = (-numel) % tile_size
    res_pad = torch.nn.functional.pad(res, (0, pad)) if pad else res
    out = (res_pad.reshape(-1, tile_size) + means.unsqueeze(-1)).reshape(-1)[:numel]
    if non_negative:
        out = out.clamp(min=0.0)
    return out
