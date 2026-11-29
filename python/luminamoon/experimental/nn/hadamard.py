from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from luminamoon.nn import RaNorm
from .._warnings import warn_experimental
from .kernels import is_triton_h16_available, triton_h16_transform


def _validate_block_size(block_size: int, last_dim: int) -> int:
    if block_size < 2 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of two >= 2, got {block_size}.")
    if last_dim % block_size != 0:
        raise ValueError(
            f"Last dimension ({last_dim}) must be divisible by block_size ({block_size})."
        )
    return int(round(math.log2(block_size)))


def hadamard_transform(
    x: torch.Tensor,
    block_size: int = 16,
    *,
    warn: bool = False,
) -> torch.Tensor:
    """Apply an orthonormal block Walsh-Hadamard transform along the last dimension.

    For even powers of two (e.g. 16, 64, 256), normalization is an exact power-of-two
    scaling factor (0.25, 0.125, 0.0625) with no square root.
    """
    if warn:
        warn_experimental("luminamoon.experimental.nn.hadamard_transform", stacklevel=3)

    stages = _validate_block_size(block_size, x.shape[-1])
    if block_size == 16 and x.is_cuda and x.dtype in (torch.float32, torch.bfloat16, torch.float16) and is_triton_h16_available():
        return triton_h16_transform(x)

    orig_dtype = x.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.bfloat16, torch.float16) else orig_dtype
    y = x.to(work_dtype).reshape(*x.shape[:-1], -1, block_size)

    # Iterative butterfly FWHT: O(N log(block_size)) without materializing a dense matrix.
    half = 1
    for _ in range(stages):
        y = y.reshape(*y.shape[:-1], block_size // (2 * half), 2, half)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], -1, block_size)
        half *= 2

    if stages % 2 == 0:
        scale = float(2.0 ** (-(stages // 2)))
    else:
        scale = 1.0 / math.sqrt(float(block_size))

    out = (y * scale).reshape(x.shape)
    return out.to(orig_dtype)


class HadamardRaNorm(nn.Module):
    """Experimental outlier-mitigating wrapper pairing Walsh-Hadamard rotation with RaNorm."""

    def __init__(
        self,
        normalized_shape: int,
        *,
        block_size: int = 16,
        eps: float = 1e-6,
        inverse_transform: bool = True,
        warn: bool = True,
    ) -> None:
        super().__init__()
        warn_experimental(
            "luminamoon.experimental.nn.HadamardRaNorm",
            "Intended for sparse-outlier or quantized regimes.",
            warn=warn,
            stacklevel=3,
        )
        _validate_block_size(block_size, normalized_shape)
        self.normalized_shape = int(normalized_shape)
        self.block_size = int(block_size)
        self.inverse_transform = bool(inverse_transform)
        self.norm = RaNorm(normalized_shape, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rotated = hadamard_transform(x, block_size=self.block_size, warn=False)
        normed = self.norm(rotated)
        if self.inverse_transform:
            return hadamard_transform(normed, block_size=self.block_size, warn=False)
        return normed


class HadamardKVCacheQuantizer:
    """Experimental INT8 KV-cache quantizer using block Walsh-Hadamard rotation."""

    def __init__(self, block_size: int = 16, *, warn: bool = True) -> None:
        warn_experimental("luminamoon.experimental.nn.HadamardKVCacheQuantizer", warn=warn, stacklevel=3)
        if block_size < 2 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of two >= 2, got {block_size}.")
        self.block_size = int(block_size)

    def quantize(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotate tensor into the Hadamard basis and quantize per block to signed INT8."""
        rot = hadamard_transform(tensor, block_size=self.block_size, warn=False)
        blocks = rot.to(torch.float32).reshape(*tensor.shape[:-1], -1, self.block_size)
        absmax = blocks.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(absmax > 0.0, absmax / 127.0, torch.ones_like(absmax))
        q = torch.clamp(torch.round(blocks / scale), -127.0, 127.0).to(torch.int8)
        return q.reshape(tensor.shape), scale.squeeze(-1).to(torch.float32)

    def dequantize(
        self,
        q_int8: torch.Tensor,
        scales: torch.Tensor,
        *,
        invert: bool = True,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Dequantize INT8 KV tensor and optionally invert the Hadamard transform."""
        blocks = q_int8.to(torch.float32).reshape(*q_int8.shape[:-1], -1, self.block_size)
        rot = (blocks * scales.unsqueeze(-1)).reshape(q_int8.shape)
        out = hadamard_transform(rot, block_size=self.block_size, warn=False) if invert else rot
        return out.to(dtype) if dtype is not None else out


__all__ = [
    "HadamardKVCacheQuantizer",
    "HadamardRaNorm",
    "hadamard_transform",
]
