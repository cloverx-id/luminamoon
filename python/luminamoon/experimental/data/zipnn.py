from __future__ import annotations

import struct
import zlib
from typing import Literal, Tuple

import numpy as np
import torch

from .._warnings import warn_experimental

_MAGIC = b"LMZ1"
_CODEC_RLE = 0
_CODEC_ZLIB = 1
_HEADER_FMT = "<4sBBBBQ"  # magic(4), version(1), ndim(1), codec(1), reserved(1), numel(8)
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_DEFAULT_MAX_OUTPUT_BYTES = 512 * 1024 * 1024  # 512 MiB anti-zip-bomb ceiling


def _rle_encode_u8(data: bytes) -> bytes:
    out = bytearray()
    n = len(data)
    i = 0
    while i < n:
        val = data[i]
        run = 1
        while i + run < n and run < 255 and data[i + run] == val:
            run += 1
        out.append(run)
        out.append(val)
        i += run
    return bytes(out)


def _rle_decode_u8(data: bytes, expected_len: int) -> bytes:
    if len(data) % 2 != 0:
        raise ValueError("Corrupted LMZ1 RLE exponent stream: odd byte length.")
    out = bytearray()
    for i in range(0, len(data), 2):
        run = data[i]
        val = data[i + 1]
        if run == 0 or len(out) + run > expected_len:
            raise ValueError("Corrupted LMZ1 RLE run out of bounds.")
        out.extend(bytes((val,)) * run)
    if len(out) != expected_len:
        raise ValueError("Decompressed RLE exponent plane size mismatch.")
    return bytes(out)


def compress_bf16_lossless(
    tensor: torch.Tensor,
    *,
    level: int = 3,
    codec: Literal["zlib", "rle"] = "zlib",
    warn: bool = True,
) -> bytes:
    """Losslessly compress a BF16 tensor via exponent bit-plane separation (shared LMZ1 format).

    Splits each 16-bit BF16 value ``[sign(1) | exp(8) | mant(7)]`` into:
      - an 8-bit exponent byte plane (compressed with ``"zlib"`` or Rust-compatible ``"rle"``)
      - an 8-bit ``(sign << 7) | mant`` byte plane (stored raw)
    Bit-exact across all 65,536 BF16 bit patterns including -0.0, subnormals, Inf, and NaN.
    """
    warn_experimental("luminamoon.experimental.data.compress_bf16_lossless", warn=warn, stacklevel=3)
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"compress_bf16_lossless requires torch.bfloat16, got {tensor.dtype}.")
    if tensor.ndim > 16:
        raise ValueError(f"Unsupported tensor rank {tensor.ndim} (max 16).")
    if codec not in ("zlib", "rle"):
        raise ValueError(f"Unsupported codec={codec!r}; expected 'zlib' or 'rle'.")

    cpu_u16 = tensor.detach().cpu().contiguous().view(torch.uint16).numpy().reshape(-1)
    numel = int(cpu_u16.size)
    exp_plane = ((cpu_u16 >> 7) & 0xFF).astype(np.uint8)
    sm_plane = (((cpu_u16 >> 8) & 0x80) | (cpu_u16 & 0x7F)).astype(np.uint8)

    if codec == "rle":
        codec_id = _CODEC_RLE
        comp_exp = _rle_encode_u8(exp_plane.tobytes())
    else:
        codec_id = _CODEC_ZLIB
        comp_exp = zlib.compress(exp_plane.tobytes(), level=int(level))
    header = struct.pack(_HEADER_FMT, _MAGIC, 1, int(tensor.ndim), codec_id, 0, numel)
    shape_bytes = b"".join(struct.pack("<Q", int(d)) for d in tensor.shape)
    comp_len_bytes = struct.pack("<Q", len(comp_exp))
    return header + shape_bytes + comp_len_bytes + comp_exp + sm_plane.tobytes()


def decompress_bf16_lossless(
    payload: bytes,
    *,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
    warn: bool = False,
) -> torch.Tensor:
    """Decode a shared LMZ1 payload (both zlib and Rust-compatible RLE) with bounds checks."""
    if warn:
        warn_experimental("luminamoon.experimental.data.decompress_bf16_lossless", stacklevel=3)
    if max_output_bytes <= 0:
        raise ValueError(f"max_output_bytes must be positive, got {max_output_bytes}.")
    if len(payload) < _HEADER_SIZE:
        raise ValueError("Truncated LMZ1 payload header.")

    magic, version, ndim, codec_id, _reserved, numel = struct.unpack_from(_HEADER_FMT, payload, 0)
    if magic != _MAGIC or version != 1:
        raise ValueError("Invalid LMZ1 header magic or unsupported version.")
    if ndim > 16:
        raise ValueError(f"Invalid tensor rank {ndim} in LMZ1 header.")
    if codec_id not in (_CODEC_RLE, _CODEC_ZLIB):
        raise ValueError(f"Unsupported LMZ1 codec id {codec_id}.")

    out_bytes = numel * 2
    if out_bytes > max_output_bytes:
        raise ValueError(
            f"Declared output size ({out_bytes} bytes) exceeds max_output_bytes ({max_output_bytes})."
        )

    offset = _HEADER_SIZE
    shape_bytes_len = ndim * 8
    if len(payload) < offset + shape_bytes_len + 8:
        raise ValueError("Truncated LMZ1 shape or exponent length field.")

    shape: Tuple[int, ...] = tuple(
        struct.unpack_from("<Q", payload, offset + 8 * i)[0] for i in range(ndim)
    )
    offset += shape_bytes_len

    max_dim = (1 << 62) - 1
    prod = 1
    for dim in shape:
        if dim > max_dim:
            raise ValueError(f"LMZ1 shape dimension ({dim}) exceeds safe int64 range.")
        prod *= dim
    if prod != numel:
        raise ValueError(f"Shape product ({prod}) does not match declared numel ({numel}).")

    (comp_exp_len,) = struct.unpack_from("<Q", payload, offset)
    offset += 8
    expected_total = offset + comp_exp_len + numel
    if len(payload) != expected_total:
        raise ValueError(f"Corrupted LMZ1 payload length: got {len(payload)}, expected {expected_total}.")

    comp_exp = payload[offset : offset + comp_exp_len]
    sm_raw = payload[offset + comp_exp_len :]

    if codec_id == _CODEC_RLE:
        exp_raw = _rle_decode_u8(comp_exp, numel)
    else:
        # Bounded zlib decompression prevents zip-bomb memory expansion.
        # Never pass max_length=0 to zlib.decompressobj().decompress() (0 means unlimited).
        dobj = zlib.decompressobj()
        try:
            exp_raw = dobj.decompress(comp_exp, max(numel, 1))
        except zlib.error as exc:
            raise ValueError(f"Corrupted LMZ1 zlib exponent stream: {exc}") from exc
        if dobj.unconsumed_tail or dobj.unused_data or not dobj.eof or len(exp_raw) != numel:
            raise ValueError("Decompressed exponent plane size mismatch or trailing zip-bomb data.")

    exp_u16 = np.frombuffer(exp_raw, dtype=np.uint8).astype(np.uint16)
    sm_u16 = np.frombuffer(sm_raw, dtype=np.uint8).astype(np.uint16)
    u16 = ((sm_u16 & 0x80) << 8) | (exp_u16 << 7) | (sm_u16 & 0x7F)
    return torch.from_numpy(u16.copy()).view(torch.bfloat16).reshape(shape)


__all__ = ["compress_bf16_lossless", "decompress_bf16_lossless"]
