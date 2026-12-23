from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._warnings import warn_experimental
from ._exp_quant_kernels import triton_tmac_2bit_gemv_lut

# 2-bit symmetric 4-level codebook: 0 -> -1.5, 1 -> -0.5, 2 -> +0.5, 3 -> +1.5
_TMAC_2BIT_LEVELS = (-1.5, -0.5, 0.5, 1.5)


def pack_2bit_weights(codes: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit integer codes (0..3) along the last dim (4 codes per uint8)."""
    if codes.ndim != 2:
        raise ValueError(f"codes must be 2D, got shape {tuple(codes.shape)}.")
    rows, cols = codes.shape
    pad = (-cols) % 4
    c = F.pad(codes.to(torch.uint8), (0, pad)) if pad else codes.to(torch.uint8)
    c4 = c.reshape(rows, -1, 4) & 0x03
    return c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)


def unpack_2bit_weights(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """Unpack 4 codes per byte back into float32 codebook levels."""
    c0 = packed & 0x03
    c1 = (packed >> 2) & 0x03
    c2 = (packed >> 4) & 0x03
    c3 = (packed >> 6) & 0x03
    codes = torch.stack((c0, c1, c2, c3), dim=-1).reshape(packed.shape[0], -1)[:, :in_features]
    lut = torch.tensor(_TMAC_2BIT_LEVELS, dtype=torch.float32, device=packed.device)
    return lut[codes.to(torch.long)]


def tmac_2bit_gemv_lut(
    x: torch.Tensor,
    packed_weights: torch.Tensor,
    row_scales: torch.Tensor,
    in_features: int,
) -> torch.Tensor:
    """0-MUL T-MAC LUT-based 2-bit matrix-vector / batched GEMV emulation.

    Groups every 2 consecutive 2-bit weights (16 combinations -> 16-entry LUT per pair of
    input activations) so inner accumulation uses only table lookups and additions.
    """
    if x.ndim < 1 or x.shape[-1] != in_features:
        raise ValueError(f"tmac_2bit_gemv_lut expected x.shape[-1]=={in_features}, got shape {tuple(x.shape)}.")
    orig_shape = x.shape[:-1]
    orig_dtype = x.dtype
    out_features = packed_weights.shape[0]
    if x.numel() == 0:
        return torch.empty((*orig_shape, out_features), dtype=orig_dtype, device=x.device)
    if x.is_cuda and packed_weights.is_cuda and row_scales.is_cuda:
        fused = triton_tmac_2bit_gemv_lut(x, packed_weights, row_scales, in_features)
        if fused is not None:
            return fused
    if x.device.type == "cpu":
        from luminamoon.nn._simd_ops import _cpu_tmac_2bit_gemv
        fused = _cpu_tmac_2bit_gemv(x, packed_weights, row_scales, in_features)
        if fused is not None:
            return fused
    x2d = x.reshape(-1, in_features).to(torch.float32)
    batch = x2d.shape[0]
    pad = (-in_features) % 4
    if pad:
        x_pad = F.pad(x2d, (0, pad))
    else:
        x_pad = x2d

    # Build 16-entry activation LUT for every 2-element pair (a0 * L[c0] + a1 * L[c1]).
    pairs = x_pad.reshape(batch, -1, 2)  # [B, G, 2]
    levels = torch.tensor(_TMAC_2BIT_LEVELS, dtype=torch.float32, device=x.device)
    l0 = levels.repeat(4)              # c0 = idx & 3
    l1 = levels.repeat_interleave(4)   # c1 = (idx >> 2) & 3
    lut = pairs[..., 0:1] * l0 + pairs[..., 1:2] * l1  # [B, G, 16]

    # Each packed byte holds 2 pairs (low nibble = pair 2*k, high nibble = pair 2*k+1).
    lo_nib = (packed_weights & 0x0F).to(torch.long)
    hi_nib = ((packed_weights >> 4) & 0x0F).to(torch.long)
    nibbles = torch.stack((lo_nib, hi_nib), dim=-1).reshape(packed_weights.shape[0], -1)  # [Out, G]

    # Gather from LUT and sum across all groups (0 multiplications in the contraction loop).
    out_features, num_groups = nibbles.shape
    g_idx = torch.arange(num_groups, device=x.device).unsqueeze(0).expand(out_features, num_groups)
    # lut[:, g_idx, nibbles] -> [B, Out, G]
    gathered = lut[:, g_idx, nibbles]
    y = gathered.sum(dim=-1) * row_scales.to(torch.float32).unsqueeze(0)
    return y.reshape(*orig_shape, out_features).to(orig_dtype)


class TMac2BitLinear(nn.Module):
    """Experimental 2-bit LUT-based inference linear layer (T-MAC 0-MUL style)."""

    packed_weight: torch.Tensor
    row_scales: torch.Tensor
    bias: Optional[torch.Tensor]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        warn: bool = True,
    ) -> None:
        super().__init__()
        warn_experimental("luminamoon.experimental.nn.TMac2BitLinear", warn=warn, stacklevel=3)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        packed_cols = (in_features + 3) // 4
        self.register_buffer("packed_weight", torch.zeros((out_features, packed_cols), dtype=torch.uint8))
        self.register_buffer("row_scales", torch.ones(out_features, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_float(cls, linear: nn.Linear, *, warn: bool = True) -> "TMac2BitLinear":
        """Quantize a trained dense nn.Linear into a 2-bit packed TMac2BitLinear."""
        layer = cls(linear.in_features, linear.out_features, bias=linear.bias is not None, warn=warn)
        with torch.no_grad():
            w = torch.nan_to_num(linear.weight.detach().to(torch.float32), nan=0.0, posinf=3.4e38, neginf=-3.4e38)
            scales = w.abs().amax(dim=-1).clamp(min=1e-12) / 1.5
            scaled = (w / scales.unsqueeze(-1)).clamp(-1.5, 1.5)
            # Nearest level in {-1.5, -0.5, +0.5, +1.5} -> code in {0, 1, 2, 3}.
            codes = torch.clamp(torch.round(scaled + 1.5), 0, 3).to(torch.uint8)
            layer.packed_weight.copy_(pack_2bit_weights(codes))
            layer.row_scales.copy_(scales)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias.detach().to(torch.float32))
        return layer.to(linear.weight.device)

    def dequantize_weight(self) -> torch.Tensor:
        return unpack_2bit_weights(self.packed_weight, self.in_features) * self.row_scales.unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and self.packed_weight.is_cuda and self.row_scales.is_cuda and (self.bias is None or self.bias.is_cuda):
            if x.ndim >= 1 and x.shape[-1] == self.in_features and x.numel() > 0:
                fused = triton_tmac_2bit_gemv_lut(x, self.packed_weight, self.row_scales, self.in_features, bias=self.bias)
                if fused is not None:
                    return fused
        if x.device.type == "cpu" and x.ndim >= 1 and x.shape[-1] == self.in_features and x.numel() > 0:
            from luminamoon.nn._simd_ops import _cpu_tmac_2bit_gemv
            fused = _cpu_tmac_2bit_gemv(x, self.packed_weight, self.row_scales, self.in_features, bias=self.bias)
            if fused is not None:
                return fused
        y = tmac_2bit_gemv_lut(x, self.packed_weight, self.row_scales, self.in_features)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y


__all__ = ["TMac2BitLinear", "pack_2bit_weights", "tmac_2bit_gemv_lut", "unpack_2bit_weights"]
