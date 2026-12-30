"""QK-Clip / MuonClip attention-logit stabilization for `luminamoon.experimental.nn`.

Implements Kimi K2 QK-Clip (arXiv:2507.20534): monitors per-head maximum attention logits
`S_max^(h) = max_{b,i,j} (q_{b,h,i} . k_{b,h,j}) / sqrt(d)` without materializing full
`[B, H, S, S]` score matrices, and rescales `W_Q` (and `W_K`) by `eta_h = min(1, tau / S_max^(h))`
after `optimizer.step()` to prevent attention-logit explosions during training.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

import torch
import torch.nn as nn


@dataclass
class QKClipStepStats:
    """Summary metrics returned by `QKClipController.clip_weights()`."""

    clipped_heads: int
    total_heads: int
    global_max_logit: float
    min_eta: float


@torch.no_grad()
def compute_max_attention_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    scale: Optional[float] = None,
    causal: bool = True,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Computes per-head maximum attention logit `[H_q]` in bounded memory (supports MHA and GQA).

    Args:
        q: Query tensor of shape `[B, H_q, S_q, D]`.
        k: Key tensor of shape `[B, H_kv, S_k, D]` (`H_q % H_kv == 0`).
        scale: Attention scale factor (defaults to `1 / sqrt(D)`).
        causal: When True, ignores future key positions `j > i + (S_k - S_q)`.
        chunk_size: Query block size used to avoid materializing full `[B, H_q, S_q, S_k]` scores.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D q and k [B, H, S, D], got {tuple(q.shape)} and {tuple(k.shape)}.")
    B, H_q, S_q, D = q.shape
    B_k, H_kv, S_k, D_k = k.shape
    if B != B_k or D != D_k or H_q % H_kv != 0:
        raise ValueError(f"Incompatible q {tuple(q.shape)} and k {tuple(k.shape)} shapes.")
    if B == 0 or S_q == 0 or S_k == 0:
        return torch.zeros((H_q,), device=q.device, dtype=torch.float32)

    eff_scale = (1.0 / math.sqrt(float(D))) if scale is None else float(scale)
    q32 = q.detach().to(torch.float32)
    k32 = k.detach().to(torch.float32)
    if H_kv != H_q:
        k32 = k32.repeat_interleave(H_q // H_kv, dim=1)
    k_t = k32.transpose(-2, -1)

    max_per_head = torch.full((H_q,), -float("inf"), device=q.device, dtype=torch.float32)
    offset = S_k - S_q
    step = max(1, int(chunk_size))

    for i0 in range(0, S_q, step):
        i1 = min(i0 + step, S_q)
        scores = torch.matmul(q32[:, :, i0:i1, :], k_t) * eff_scale
        if causal:
            q_pos = torch.arange(i0, i1, device=q.device)[:, None] + offset
            k_pos = torch.arange(S_k, device=q.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, -float("inf"))
        chunk_max = scores.amax(dim=(0, 2, 3))
        max_per_head = torch.maximum(max_per_head, chunk_max)

    return torch.where(torch.isfinite(max_per_head), max_per_head, torch.zeros_like(max_per_head))


@torch.no_grad()
def qk_clip_weights(
    w_q: torch.Tensor,
    w_k: Optional[torch.Tensor],
    max_logits: torch.Tensor,
    *,
    tau: float = 100.0,
    alpha: float = 0.5,
    num_q_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
    b_q: Optional[torch.Tensor] = None,
    b_k: Optional[torch.Tensor] = None,
) -> tuple[int, float]:
    """Rescales per-head rows of `w_q` (and optionally `w_k`) in-place so max logits <= `tau`.

    For MHA (`num_q_heads == num_kv_heads`), scales `w_q[h]` by `eta_h^alpha` and `w_k[h]` by
    `eta_h^(1 - alpha)` where `eta_h = min(1, tau / max_logits[h])`.
    For GQA (`num_kv_heads < num_q_heads`), scales shared `w_k[g]` by the group maximum
    `eta_kv[g] = max_{h in g} eta_h^(1 - alpha)` and `w_q[h]` by `eta_h / eta_kv[g]` so every
    scaling factor stays <= 1.0 and unclipped sibling query heads keep their logits unchanged.
    """
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"tau must be positive finite, got {tau}.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    if max_logits.ndim != 1:
        raise ValueError(f"max_logits must be 1D [H_q], got shape {tuple(max_logits.shape)}.")

    h_q = int(max_logits.shape[0]) if num_q_heads is None else int(num_q_heads)
    if h_q <= 0 or w_q.shape[0] % h_q != 0:
        raise ValueError(f"w_q out_features ({w_q.shape[0]}) must be divisible by num_q_heads ({h_q}).")
    head_dim_q = w_q.shape[0] // h_q

    s_max = max_logits.to(device=w_q.device, dtype=torch.float32)
    need_clip = torch.isfinite(s_max) & (s_max > float(tau))
    clipped_count = int(need_clip.sum().item())
    if clipped_count == 0:
        return 0, 1.0

    eta = torch.where(need_clip, float(tau) / s_max.clamp(min=1e-12), torch.ones_like(s_max))
    min_eta = float(eta.min().item())

    if w_k is None or alpha == 1.0:
        q_scale = eta
        k_scale = None
    else:
        h_kv = h_q if num_kv_heads is None else int(num_kv_heads)
        if h_kv <= 0 or h_q % h_kv != 0 or w_k.shape[0] % h_kv != 0:
            raise ValueError(
                f"Incompatible GQA shapes: w_k={tuple(w_k.shape)}, num_q_heads={h_q}, num_kv_heads={h_kv}."
            )
        group_size = h_q // h_kv
        if group_size == 1:
            q_scale = torch.pow(eta, float(alpha))
            k_scale = torch.pow(eta, 1.0 - float(alpha))
        else:
            # Shared KV head scales by group max eta^(1-alpha) so both k_scale and q_scale stay <= 1.0.
            k_scale = torch.pow(eta.reshape(h_kv, group_size).amax(dim=1), 1.0 - float(alpha))
            k_expanded = k_scale.repeat_interleave(group_size)
            q_scale = eta / k_expanded.clamp(min=1e-12)

    q_view = w_q.view(h_q, head_dim_q, -1)
    q_view.mul_(q_scale.to(dtype=w_q.dtype).view(h_q, 1, 1))
    if b_q is not None:
        b_q.view(h_q, head_dim_q).mul_(q_scale.to(dtype=b_q.dtype).view(h_q, 1))

    if k_scale is not None and w_k is not None:
        h_kv_eff = int(k_scale.shape[0])
        head_dim_k = w_k.shape[0] // h_kv_eff
        w_k.view(h_kv_eff, head_dim_k, -1).mul_(k_scale.to(dtype=w_k.dtype).view(h_kv_eff, 1, 1))
        if b_k is not None:
            b_k.view(h_kv_eff, head_dim_k).mul_(k_scale.to(dtype=b_k.dtype).view(h_kv_eff, 1))

    return clipped_count, min_eta


class QKClipController:
    """Stateful controller applying Kimi K2 QK-Clip across registered attention layers after each step."""

    def __init__(self, *, tau: float = 100.0, alpha: float = 0.5) -> None:
        if tau <= 0.0 or not math.isfinite(tau):
            raise ValueError(f"tau must be positive finite, got {tau}.")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
        self.tau = float(tau)
        self.alpha = float(alpha)
        self._layers: dict[str, dict[str, Any]] = {}
        self._recorded: dict[str, torch.Tensor] = {}

    def register_layer(
        self,
        name: str,
        q_proj: nn.Linear,
        k_proj: Optional[nn.Linear] = None,
        *,
        num_q_heads: int,
        num_kv_heads: Optional[int] = None,
    ) -> None:
        self._layers[name] = {
            "q_proj": q_proj,
            "k_proj": k_proj,
            "num_q_heads": int(num_q_heads),
            "num_kv_heads": int(num_kv_heads) if num_kv_heads is not None else int(num_q_heads),
        }

    @torch.no_grad()
    def record_qk(
        self,
        name: str,
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        scale: Optional[float] = None,
        causal: bool = True,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        s_max = compute_max_attention_logits(q, k, scale=scale, causal=causal, chunk_size=chunk_size)
        return self.record_max_scores(name, s_max)

    @torch.no_grad()
    def record_max_scores(self, name: str, max_logits: torch.Tensor) -> torch.Tensor:
        if name not in self._layers:
            raise KeyError(f"Attention layer {name!r} is not registered with QKClipController.")
        cur = max_logits.detach().to(torch.float32)
        expected_h = int(self._layers[name]["num_q_heads"])
        if cur.ndim != 1 or cur.shape[0] != expected_h:
            raise ValueError(
                f"Expected max_logits shape ({expected_h},) for layer {name!r}, got {tuple(cur.shape)}."
            )
        prev = self._recorded.get(name)
        self._recorded[name] = torch.maximum(prev, cur) if prev is not None else cur
        return self._recorded[name]

    @torch.no_grad()
    def clip_weights(self) -> QKClipStepStats:
        """Applies QK-Clip to all recorded layers and clears step buffers."""
        clipped_total = 0
        heads_total = 0
        global_max = 0.0
        min_eta = 1.0

        for name, s_max in self._recorded.items():
            meta = self._layers[name]
            q_proj: nn.Linear = meta["q_proj"]
            k_proj: Optional[nn.Linear] = meta["k_proj"]
            heads_total += int(s_max.shape[0])
            layer_max = float(s_max.max().item()) if s_max.numel() > 0 else 0.0
            if layer_max > global_max:
                global_max = layer_max
            n_clipped, layer_eta = qk_clip_weights(
                q_proj.weight,
                k_proj.weight if k_proj is not None else None,
                s_max,
                tau=self.tau,
                alpha=self.alpha,
                num_q_heads=meta["num_q_heads"],
                num_kv_heads=meta["num_kv_heads"],
                b_q=q_proj.bias,
                b_k=k_proj.bias if k_proj is not None else None,
            )
            clipped_total += n_clipped
            if layer_eta < min_eta:
                min_eta = layer_eta

        self._recorded.clear()
        return QKClipStepStats(
            clipped_heads=clipped_total,
            total_heads=heads_total,
            global_max_logit=global_max,
            min_eta=min_eta,
        )


__all__ = ["QKClipController", "QKClipStepStats", "compute_max_attention_logits", "qk_clip_weights"]
