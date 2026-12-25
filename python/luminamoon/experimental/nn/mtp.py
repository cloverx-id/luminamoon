"""Multi-Token Prediction (MTP) on top of chunked `LinearCrossEntropy` for `luminamoon.experimental.nn`.

Implements DeepSeek-V3 style sequential MTP (arXiv:2412.19437) and Gloeckle et al. parallel MTP
(arXiv:2404.19737), reusing `luminamoon.nn.RaNorm`, `luminamoon.nn.RaSwiGLU`, and
`luminamoon.nn.linear_cross_entropy` one-way so multi-depth prediction avoids materializing
full `[B, S, V]` logit tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
import torch.nn as nn

from luminamoon.nn import RaNorm, RaSwiGLU, linear_cross_entropy


@dataclass
class MTPOutput:
    """Structured output returned by `MultiTokenPrediction.forward()`."""

    total_loss: torch.Tensor
    main_loss: torch.Tensor
    mtp_losses: tuple[torch.Tensor, ...]
    mtp_hidden_states: tuple[torch.Tensor, ...]


class _DefaultMTPFFN(nn.Module):
    """Lightweight pre-norm residual `RaSwiGLU` refinement block for one MTP depth."""

    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.norm = RaNorm(d_model)
        self.ffn = RaSwiGLU(d_model, hidden_dim or max(d_model, int(d_model * 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


class MTPDepthBlock(nn.Module):
    """Single MTP prediction-depth module projecting hidden state (and shifted embedding) to next depth."""

    def __init__(
        self,
        d_model: int,
        *,
        mode: Literal["sequential", "parallel"] = "sequential",
        block_factory: Callable[[int], nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}")
        if mode not in ("sequential", "parallel"):
            raise ValueError(f"mode must be 'sequential' or 'parallel', got {mode!r}")
        self.d_model = int(d_model)
        self.mode = mode
        self.norm_h = RaNorm(d_model)
        # Split [W_h | W_e] avoids allocating and copying a [B, S, 2*D] concatenation buffer.
        self.proj_h = nn.Linear(d_model, d_model, bias=False)
        if mode == "sequential":
            self.norm_e: nn.Module | None = RaNorm(d_model)
            self.proj_e: nn.Module | None = nn.Linear(d_model, d_model, bias=False)
        else:
            self.norm_e = None
            self.proj_e = None
        self.transform = block_factory(d_model) if block_factory is not None else _DefaultMTPFFN(d_model)

    def forward(self, h_prev: torch.Tensor, tok_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj_h(self.norm_h(h_prev))
        if self.mode == "sequential":
            if tok_emb is None:
                raise ValueError("Sequential MTPDepthBlock requires tok_emb.")
            assert self.norm_e is not None and self.proj_e is not None
            h = h + self.proj_e(self.norm_e(tok_emb))
        return self.transform(h)


def _lookup_embeddings(embed_tokens: Any, token_ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    safe_ids = token_ids.clamp(0, max(0, vocab_size - 1))
    if isinstance(embed_tokens, nn.Embedding):
        return embed_tokens(safe_ids)
    if callable(embed_tokens):
        res: Any = embed_tokens(safe_ids)
        return res
    if isinstance(embed_tokens, torch.Tensor):
        return torch.nn.functional.embedding(safe_ids, embed_tokens)
    raise TypeError(
        "embed_tokens must be an nn.Embedding, callable, or 2D embedding weight Tensor."
    )


def _masked_mean(losses_1d: torch.Tensor, targets_1d: torch.Tensor, ignore_index: int, vocab_size: int) -> torch.Tensor:
    valid = (targets_1d != ignore_index) & (targets_1d >= 0) & (targets_1d < vocab_size)
    count = valid.sum()
    denom = count.clamp(min=1).to(losses_1d.dtype)
    return torch.where(count > 0, losses_1d.sum() / denom, losses_1d.sum() * 0.0)


class MultiTokenPrediction(nn.Module):
    """Multi-Token Prediction head backed by chunked `LinearCrossEntropy`.

    Predicts `1 + depth` future tokens per position while sharing `lm_head_weight` across all
    depths and batching their cross-entropy evaluation into a single chunked `LinearCrossEntropy`
    call so no `[B, S, V]` logit tensor is materialized.
    """

    def __init__(
        self,
        d_model: int,
        *,
        depth: int = 1,
        mode: Literal["sequential", "parallel"] = "sequential",
        mtp_weight: float = 0.3,
        main_weight: float = 1.0,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        logit_scale: float = 1.0,
        chunk_size: int | None = None,
        batched_lce: bool = True,
        block_factory: Callable[[int], nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}")
        if depth <= 0:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if mtp_weight < 0.0 or main_weight < 0.0:
            raise ValueError("mtp_weight and main_weight must be >= 0.0")
        self.d_model = int(d_model)
        self.depth = int(depth)
        self.mode = mode
        self.mtp_weight = float(mtp_weight)
        self.main_weight = float(main_weight)
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)
        self.logit_scale = float(logit_scale)
        self.chunk_size = chunk_size
        self.batched_lce = bool(batched_lce)
        self.blocks = nn.ModuleList(
            [MTPDepthBlock(d_model, mode=mode, block_factory=block_factory) for _ in range(self.depth)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        targets: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        embed_tokens: Any | None = None,
        lm_head_bias: torch.Tensor | None = None,
    ) -> MTPOutput:
        """Computes main next-token loss plus `depth` MTP losses using shared `lm_head_weight`."""
        if hidden_states.ndim != 3:
            raise ValueError(f"Expected 3D hidden_states [B, S, D], got {tuple(hidden_states.shape)}")
        B, S, D = hidden_states.shape
        if D != self.d_model:
            raise ValueError(f"Expected hidden dim {self.d_model}, got {D}")
        if targets.shape != (B, S):
            raise ValueError(f"Expected targets shape {(B, S)}, got {tuple(targets.shape)}")
        if lm_head_weight.ndim != 2 or lm_head_weight.shape[1] != D:
            raise ValueError(
                f"Expected lm_head_weight shape [V, {D}], got {tuple(lm_head_weight.shape)}"
            )
        if self.mode == "sequential" and embed_tokens is None:
            raise ValueError("Sequential MultiTokenPrediction requires embed_tokens.")

        V = int(lm_head_weight.shape[0])
        active_depth = min(self.depth, max(0, S - 1))

        # Build depth-1..active_depth representations causally.
        # Position t at depth k predicts targets[:, t + k] conditioned on targets[:, t + k - 1].
        # Masking invalid cond_ids prevents cross-document leakage in packed batches and avoids
        # spurious gradients on embedding row 0.
        mtp_hiddens: list[torch.Tensor] = []
        mtp_targets: list[torch.Tensor] = []
        h_prev = hidden_states
        chain_valid: torch.Tensor | None = None
        for k in range(1, active_depth + 1):
            s_k = S - k
            h_in = h_prev[:, :s_k, :] if self.mode == "sequential" else hidden_states[:, :s_k, :]
            tok_emb = None
            t_k = targets[:, k : k + s_k]
            if self.mode == "sequential":
                cond_ids = targets[:, k - 1 : k - 1 + s_k]
                cond_valid = (cond_ids != self.ignore_index) & (cond_ids >= 0) & (cond_ids < V)
                chain_valid = cond_valid if chain_valid is None else (chain_valid[:, :-1] & cond_valid)
                tok_emb = _lookup_embeddings(embed_tokens, cond_ids, V).to(dtype=hidden_states.dtype)
                tok_emb = tok_emb * chain_valid.unsqueeze(-1).to(dtype=hidden_states.dtype)
                t_k = torch.where(chain_valid, t_k, self.ignore_index)
            h_k = self.blocks[k - 1](h_in, tok_emb)
            mtp_hiddens.append(h_k)
            mtp_targets.append(t_k)
            h_prev = h_k

        lce_kwargs: dict[str, Any] = dict(
            bias=lm_head_bias,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
            logit_scale=self.logit_scale,
            chunk_size=self.chunk_size,
        )

        if self.batched_lce and active_depth > 0:
            # Single batched LCE pass reads lm_head_weight once per chunk and maximizes GEMM batch size.
            h_list = [hidden_states.reshape(-1, D)] + [h_k.reshape(-1, D) for h_k in mtp_hiddens]
            t_list = [targets.reshape(-1)] + [t_k.reshape(-1) for t_k in mtp_targets]
            splits = [t.numel() for t in t_list]
            h_all = torch.cat(h_list, dim=0)
            t_all = torch.cat(t_list, dim=0)
            losses_all = linear_cross_entropy(
                h_all, lm_head_weight, t_all, reduction="none", **lce_kwargs
            )
            loss_chunks = losses_all.split(splits, dim=0)
            main_loss = _masked_mean(loss_chunks[0], t_list[0], self.ignore_index, V)
            mtp_losses = tuple(
                _masked_mean(loss_chunks[i + 1], t_list[i + 1], self.ignore_index, V)
                for i in range(active_depth)
            )
        else:
            main_loss = linear_cross_entropy(
                hidden_states, lm_head_weight, targets, reduction="mean", **lce_kwargs
            )
            mtp_losses = tuple(
                linear_cross_entropy(h_k, lm_head_weight, t_k, reduction="mean", **lce_kwargs)
                for h_k, t_k in zip(mtp_hiddens, mtp_targets, strict=True)
            )

        total_loss = self.main_weight * main_loss
        if active_depth > 0 and self.mtp_weight > 0.0:
            scale = self.mtp_weight / float(active_depth)
            for l_k in mtp_losses:
                total_loss = total_loss + scale * l_k

        return MTPOutput(
            total_loss=total_loss,
            main_loss=main_loss,
            mtp_losses=mtp_losses,
            mtp_hidden_states=tuple(mtp_hiddens),
        )

    @torch.no_grad()
    def draft_step(
        self,
        h_last: torch.Tensor,
        next_token_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        embed_tokens: Any | None = None,
        lm_head_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Greedily drafts `depth` speculative future token IDs from the last hidden state `[B, D]`."""
        if h_last.ndim == 2:
            h_cur = h_last.unsqueeze(1)
        elif h_last.ndim == 3 and h_last.shape[1] == 1:
            h_cur = h_last
        else:
            raise ValueError(f"Expected h_last shape [B, D] or [B, 1, D], got {tuple(h_last.shape)}")
        if self.mode == "sequential" and embed_tokens is None:
            raise ValueError("Sequential draft_step requires embed_tokens.")

        V = int(lm_head_weight.shape[0])
        tok_cur = next_token_ids.reshape(-1, 1)
        if self.mode == "sequential" and tok_cur.shape[0] != h_cur.shape[0]:
            raise ValueError(
                f"next_token_ids batch size ({tok_cur.shape[0]}) must match h_last batch size ({h_cur.shape[0]})."
            )
        w_lm = lm_head_weight if lm_head_weight.dtype == h_cur.dtype else lm_head_weight.to(h_cur.dtype)
        b_lm = (
            lm_head_bias
            if (lm_head_bias is None or lm_head_bias.dtype == h_cur.dtype)
            else lm_head_bias.to(h_cur.dtype)
        )
        drafts: list[torch.Tensor] = []
        hiddens: list[torch.Tensor] = []
        for k in range(self.depth):
            h_in = h_cur if self.mode == "sequential" else (h_last.unsqueeze(1) if h_last.ndim == 2 else h_last)
            tok_emb = None
            if self.mode == "sequential":
                tok_emb = _lookup_embeddings(embed_tokens, tok_cur, V).to(dtype=h_cur.dtype)
            h_next = self.blocks[k](h_in, tok_emb)
            logits = torch.nn.functional.linear(h_next.squeeze(1), w_lm, b_lm)
            if self.logit_scale != 1.0:
                logits = logits * self.logit_scale
            tok_cur = logits.argmax(dim=-1, keepdim=True)
            drafts.append(tok_cur)
            hiddens.append(h_next.squeeze(1))
            h_cur = h_next
        return torch.cat(drafts, dim=1), tuple(hiddens)


__all__ = ["MTPDepthBlock", "MTPOutput", "MultiTokenPrediction"]
