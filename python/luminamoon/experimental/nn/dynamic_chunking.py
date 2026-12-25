"""H-Net Tokenizer-Free Dynamic Chunking modules for `luminamoon.experimental.nn`.

Implements cosine-similarity boundary routing, ratio load-balancing loss, dynamic chunk
gathering, and fused EMA smoothing dechunking with Straight-Through Estimator (STE) upsampling
(Hwang, Wang, & Gu, 2025, arXiv:2507.07955), reusing `luminamoon.nn.RaNorm` one-way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from luminamoon.nn import RaNorm

from ._dynamic_chunking_kernels import hnet_ema_scan
from ._dynamic_chunking_pack_kernels import hnet_chunk_pack, hnet_dechunk_upsample
from ._dynamic_chunking_router_kernels import hnet_cosine_router


def hnet_ratio_loss(
    b_hard: torch.Tensor,
    p: torch.Tensor,
    target_ratio: float = 4.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes the H-Net ratio loss anchoring learned compression to `target_ratio` (N > 1)."""
    if target_ratio <= 1.0:
        raise ValueError(f"target_ratio must be > 1.0, got {target_ratio}")
    if b_hard.shape != p.shape:
        raise ValueError(f"b_hard {tuple(b_hard.shape)} and p {tuple(p.shape)} must match")

    if valid_mask is not None:
        m = valid_mask.to(dtype=p.dtype)
        denom = m.sum().clamp(min=1.0)
        f_frac = (b_hard.to(dtype=p.dtype) * m).sum() / denom
        g_mean = (p * m).sum() / denom
    else:
        f_frac = b_hard.to(dtype=p.dtype).mean()
        g_mean = p.mean()

    n = float(target_ratio)
    return (n / (n - 1.0)) * ((n - 1.0) * f_frac * g_mean + (1.0 - f_frac) * (1.0 - g_mean))


def string_tensor_to_byte_batch(
    st: Any,
    max_len: int = 256,
    *,
    device: str | Any = "cpu",
    pad_id: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Converts a `StringTensor` into padded `[B, max_len]` raw UTF-8 byte IDs and a boolean mask."""
    if max_len <= 0:
        raise ValueError(f"max_len must be > 0, got {max_len}")
    offsets, payload = st.to_torch_gpu(device="cpu")
    n = len(st)
    x = torch.full((n, max_len), int(pad_id), dtype=torch.long)
    mask = torch.zeros((n, max_len), dtype=torch.bool)
    for i in range(n):
        s = int(offsets[i].item())
        e = int(offsets[i + 1].item())
        seg = payload[s:e][:max_len].to(torch.long)
        seg_len = seg.numel()
        if seg_len > 0:
            x[i, :seg_len] = seg
            mask[i, :seg_len] = True
    return x.to(device), mask.to(device)


@dataclass
class DynamicChunkState:
    """Routing metadata preserved between `DynamicChunker.chunk()` and `dechunk()`."""

    h_enc: torch.Tensor
    b_hard: torch.Tensor
    p: torch.Tensor
    p_chunks: torch.Tensor
    chunk_pad_mask: torch.Tensor
    ratio_loss: torch.Tensor
    chunk_idx: torch.Tensor | None = None
    chunk_starts: torch.Tensor | None = None
    counts: torch.Tensor | None = None


class DynamicChunkingRouter(nn.Module):
    """Cosine-similarity boundary router predicting per-position chunk start probabilities."""

    def __init__(
        self,
        d_model: int,
        *,
        target_ratio: float = 4.0,
        threshold: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}")
        if target_ratio <= 1.0:
            raise ValueError(f"target_ratio must be > 1.0, got {target_ratio}")
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        self.d_model = int(d_model)
        self.target_ratio = float(target_ratio)
        self.threshold = float(threshold)
        self.eps = float(eps)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input [B, L, D], got {tuple(x.shape)}")
        B, L, _ = x.shape
        if B == 0 or L == 0:
            raise ValueError(f"Expected non-empty batch and sequence length, got {tuple(x.shape)}")
        if L == 1:
            p = torch.ones((B, 1), device=x.device, dtype=x.dtype)
        elif x.is_cuda:
            # Fuse W_q and W_k into one contiguous GEMM so x is read from VRAM once.
            qk_weight = torch.cat([self.w_q.weight, self.w_k.weight], dim=0)
            qk = F.linear(x, qk_weight)
            q_raw, k_raw = qk.split(self.d_model, dim=-1)
            p = hnet_cosine_router(q_raw, k_raw, eps=self.eps)
        else:
            ones = torch.ones((B, 1), device=x.device, dtype=x.dtype)
            q = F.normalize(self.w_q(x[:, 1:]), dim=-1, eps=self.eps)
            k = F.normalize(self.w_k(x[:, :-1]), dim=-1, eps=self.eps)
            cos_sim = (q * k).sum(dim=-1).clamp(-1.0, 1.0)
            p = torch.cat([ones, 0.5 * (1.0 - cos_sim)], dim=1)

        b_hard = (p >= self.threshold).to(dtype=x.dtype)
        b_hard[:, 0] = 1.0
        if valid_mask is not None:
            b_hard = b_hard * valid_mask.to(dtype=x.dtype)

        r_loss = hnet_ratio_loss(b_hard, p, target_ratio=self.target_ratio, valid_mask=valid_mask)
        return b_hard, p, r_loss


class DynamicChunker(nn.Module):
    """End-to-end H-Net Dynamic Chunking wrapper (chunk -> latent backbone -> EMA dechunk)."""

    def __init__(
        self,
        d_model: int,
        *,
        target_ratio: float = 4.0,
        threshold: float = 0.5,
        use_residual_skip: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.router = DynamicChunkingRouter(
            d_model, target_ratio=target_ratio, threshold=threshold
        )
        self.norm = RaNorm(d_model)
        self.skip_proj = nn.Linear(d_model, d_model) if use_residual_skip else None

    def chunk(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, DynamicChunkState]:
        """Compresses `[B, L, D]` into `[B, M_max, D]` latent chunks at learned boundaries."""
        h_enc = self.norm(x)
        b_hard, p, ratio_loss = self.router(h_enc, valid_mask=valid_mask)

        b_bool = b_hard > 0.5
        counts = b_bool.sum(dim=1)
        m_max = int(counts.clamp(min=1).max().item())

        slot_idx = (b_bool.long().cumsum(dim=1) - 1).clamp(0, m_max - 1)
        z_chunks, p_chunks, chunk_starts = hnet_chunk_pack(h_enc, p, b_bool, slot_idx, m_max)
        chunk_pad_mask = torch.arange(m_max, device=x.device).unsqueeze(0) >= counts.unsqueeze(1)

        state = DynamicChunkState(
            h_enc=h_enc,
            b_hard=b_hard,
            p=p,
            p_chunks=p_chunks,
            chunk_pad_mask=chunk_pad_mask,
            ratio_loss=ratio_loss,
            chunk_idx=slot_idx,
            chunk_starts=chunk_starts,
            counts=counts,
        )
        return z_chunks, state

    def dechunk(self, z_latent: torch.Tensor, state: DynamicChunkState) -> torch.Tensor:
        """Applies fused EMA smoothing scan, causal upsampling, STE confidence scaling, and skip."""
        z_bar = hnet_ema_scan(z_latent, state.p_chunks)
        m_max = z_bar.size(1)
        chunk_idx = (
            state.chunk_idx
            if state.chunk_idx is not None
            else (state.b_hard.long().cumsum(dim=1) - 1).clamp(0, m_max - 1)
        )
        skip = self.skip_proj(state.h_enc) if self.skip_proj is not None else None
        return hnet_dechunk_upsample(
            z_bar,
            state.p,
            skip,
            chunk_idx,
            state.b_hard,
            state.chunk_starts,
            state.counts,
        )

    def forward(
        self,
        x: torch.Tensor,
        backbone_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs `chunk -> backbone_fn(z_chunks, chunk_pad_mask) -> dechunk` end to end."""
        z_chunks, state = self.chunk(x, valid_mask=valid_mask)
        z_latent = backbone_fn(z_chunks, state.chunk_pad_mask)
        out = self.dechunk(z_latent, state)
        return out, state.ratio_loss, state.b_hard, state.p


__all__ = [
    "DynamicChunkState",
    "DynamicChunker",
    "DynamicChunkingRouter",
    "hnet_ema_scan",
    "hnet_ratio_loss",
    "string_tensor_to_byte_batch",
]
