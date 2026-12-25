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
        ones = torch.ones((B, 1), device=x.device, dtype=x.dtype)
        if L == 1:
            p = ones
        else:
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
        B, L, D = x.shape
        h_enc = self.norm(x)
        b_hard, p, ratio_loss = self.router(h_enc, valid_mask=valid_mask)

        counts = b_hard.long().sum(dim=1).clamp(min=1)
        m_max = int(counts.max().item())
        z_chunks = torch.zeros((B, m_max, D), device=x.device, dtype=x.dtype)
        p_chunks = torch.ones((B, m_max), device=x.device, dtype=x.dtype)
        chunk_pad_mask = torch.ones((B, m_max), device=x.device, dtype=torch.bool)

        for i in range(B):
            idx = torch.nonzero(b_hard[i] > 0.5, as_tuple=False).squeeze(-1)
            m = idx.numel()
            if m > 0:
                z_chunks[i, :m] = h_enc[i, idx]
                p_chunks[i, :m] = p[i, idx]
                chunk_pad_mask[i, :m] = False
            else:
                z_chunks[i, 0] = h_enc[i, 0]
                p_chunks[i, 0] = p[i, 0]
                chunk_pad_mask[i, 0] = True

        state = DynamicChunkState(
            h_enc=h_enc,
            b_hard=b_hard,
            p=p,
            p_chunks=p_chunks,
            chunk_pad_mask=chunk_pad_mask,
            ratio_loss=ratio_loss,
        )
        return z_chunks, state

    def dechunk(self, z_latent: torch.Tensor, state: DynamicChunkState) -> torch.Tensor:
        """Applies fused EMA smoothing scan, causal upsampling, STE confidence scaling, and skip."""
        z_bar = hnet_ema_scan(z_latent, state.p_chunks)
        m_max = z_bar.size(1)
        chunk_idx = (state.b_hard.long().cumsum(dim=1) - 1).clamp(0, m_max - 1)
        z_up = torch.gather(z_bar, 1, chunk_idx.unsqueeze(-1).expand(-1, -1, self.d_model))

        c_soft = state.b_hard * state.p + (1.0 - state.b_hard) * (1.0 - state.p)
        c_ste = c_soft + (1.0 - c_soft).detach()
        out = c_ste.unsqueeze(-1) * z_up
        if self.skip_proj is not None:
            out = out + self.skip_proj(state.h_enc)
        return out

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
