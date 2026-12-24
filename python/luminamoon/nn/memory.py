"""Orthogonal hub, directive gating, and differentiable two-tier memory modules for luminamoon.nn."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Tuple

from ._attention_dispatch import AttentionBackend, dispatch_attention, validate_attention_backend
from ._causal_check import assert_causal_no_leak
from ._compat import BaseModule, _HAS_TORCH, _HAS_TRITON, _is_torch_compiling, nn, torch
from ._latent_attention import SlotCrossAttention
from ._orthogonal_hub import OrthogonalHub
from .kernels._gate_kernels import triton_directive_gate_film
from .norm import RaNorm


class DirectiveGate(BaseModule):
    """Pre-norm directive-conditioned gating and FiLM modulation over chunk summaries.

    Applies `RaNorm` before scaling and shifting so cosine-alignment weights and
    channel-wise FiLM parameters are preserved rather than canceled by post-norm
    scale homogeneity.

    Note:
        Because `forward` mean-pools `directive_tokens` across the sequence dimension,
        causal autoregressive language models must pass only past or prefix tokens
        (e.g., past memory chunks or system/prompt prefix) as `directive_tokens`—never
        the full target sequence being predicted—to avoid future-token leakage.
        Use `assert_causal_no_leak(...)` to verify zero leakage before training.
    """

    def __init__(
        self,
        dim: int,
        init_logit_scale: float = 4.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("DirectiveGate requires PyTorch.")
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}.")

        self.dim = int(dim)
        self.eps = float(eps)
        self.chunk_norm = RaNorm(self.dim, eps=self.eps, elementwise_affine=True, bias=False)
        self.directive_norm = RaNorm(self.dim, eps=self.eps, elementwise_affine=True, bias=False)
        self.directive_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.film = nn.Linear(self.dim, 2 * self.dim, bias=False)
        nn.init.normal_(self.film.weight, mean=0.0, std=0.02)
        self.logit_scale = nn.Parameter(torch.tensor(float(init_logit_scale)))

    def forward(self, chunks: Any, directive_tokens: Optional[Any] = None) -> Any:
        if chunks.shape[1] == 0:
            return chunks
        h = self.chunk_norm(chunks)
        d_in = chunks[:, -min(2, int(chunks.shape[1])) :] if directive_tokens is None else directive_tokens
        if d_in.shape[1] == 0:
            return h
        d_vec = self.directive_norm(self.directive_proj(d_in.mean(dim=1, keepdim=True)))
        gamma, beta = self.film(d_vec).chunk(2, dim=-1)
        if _HAS_TRITON and h.is_cuda and not _is_torch_compiling():
            fused = triton_directive_gate_film(h, d_vec, gamma, beta, self.logit_scale, self.eps)
            if fused is not None:
                return fused
        align = torch.nn.functional.cosine_similarity(h, d_vec, dim=-1, eps=self.eps).unsqueeze(-1)
        gate = torch.sigmoid(self.logit_scale * align)
        return h * (0.25 + 1.75 * gate) * (1.0 + gamma) + gate * beta

    def extra_repr(self) -> str:
        return f"dim={self.dim}"


class TwoTierMemory(BaseModule):
    """Differentiable multi-head two-tier memory selector with L1 leading slots and L2 query-gated slots.

    Scores each chunk using token-level max cosine similarity per head followed
    by normalized LogSumExp across heads so multi-topic queries do not collapse
    under query averaging. Supports optional learned query/key projections and
    optional soft-only mode (`use_topk=False`) during warmup.

    Note:
        Because `forward` aggregates across all positions of `query` (`max` over `q_len`),
        causal autoregressive language models must pass only past or prefix tokens
        (e.g., past chunk summaries or prompt prefix) as `query`—never the full target
        sequence being predicted—to avoid future-token leakage.
        Use `assert_causal_no_leak(...)` to verify zero leakage before training.
    """

    def __init__(
        self,
        dim: int,
        max_l1: int = 16,
        max_l2: int = 32,
        num_heads: int = 4,
        use_projections: bool = True,
        use_topk: bool = True,
        threshold: float = 0.0,
        temperature: float = 0.25,
        memory_dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("TwoTierMemory requires PyTorch.")
        if dim <= 0 or max_l1 <= 0 or max_l2 <= 0:
            raise ValueError(f"dim, max_l1, and max_l2 must be > 0, got ({dim}, {max_l1}, {max_l2}).")
        if num_heads <= 0 or dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}) with num_heads > 0.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        if not (0.0 <= float(memory_dropout) < 1.0):
            raise ValueError(f"memory_dropout must be in [0.0, 1.0), got {memory_dropout}.")

        self.dim = int(dim)
        self.max_l1 = int(max_l1)
        self.max_l2 = int(max_l2)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.use_projections = bool(use_projections)
        self.use_topk = bool(use_topk)
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.memory_dropout = float(memory_dropout)
        self.eps = float(eps)
        self.q_proj: Optional[Any] = nn.Linear(self.dim, self.dim, bias=False) if self.use_projections else None
        self.k_proj: Optional[Any] = nn.Linear(self.dim, self.dim, bias=False) if self.use_projections else None
        self.norm_l1 = RaNorm(self.dim, eps=self.eps, elementwise_affine=True, bias=False)
        self.norm_l2 = RaNorm(self.dim, eps=self.eps, elementwise_affine=True, bias=False)

    def encode_keys(self, chunks: Any) -> Any:
        """Project and L2-normalize memory keys to `(B, num_heads, N, head_dim)` for reuse across queries."""
        batch, num_chunks, _ = chunks.shape
        compute_dtype = torch.float64 if chunks.dtype == torch.float64 else torch.float32
        k_in = self.k_proj(chunks) if self.k_proj is not None else chunks
        k_heads = k_in.reshape(batch, num_chunks, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k_unit = torch.nn.functional.normalize(k_heads.to(compute_dtype), p=2, dim=-1, eps=self.eps)
        return k_unit.to(dtype=chunks.dtype)

    def forward(
        self,
        chunks: Optional[Any],
        query: Optional[Any] = None,
        *,
        use_topk: Optional[bool] = None,
        cached_keys: Optional[Any] = None,
    ) -> Tuple[Any, Any]:
        if chunks is None:
            if query is None:
                raise ValueError("TwoTierMemory.forward requires either chunks or query to infer device/dtype.")
            empty = torch.empty((query.shape[0], 0, self.dim), device=query.device, dtype=query.dtype)
            return empty, empty
        batch, num_chunks, hidden_dim = chunks.shape
        if num_chunks == 0 or (
            self.training and self.memory_dropout > 0.0 and not _is_torch_compiling()
            and float(torch.rand((), device=chunks.device).item()) < self.memory_dropout
        ):
            empty = torch.empty((batch, 0, hidden_dim), device=chunks.device, dtype=chunks.dtype)
            return empty, empty
        q_src = chunks[:, -min(2, num_chunks) :] if query is None else query
        q_len = q_src.shape[1]
        if q_len == 0:
            l1 = self.norm_l1(chunks[:, : min(num_chunks, self.max_l1), :])
            empty_l2 = torch.empty((batch, 0, hidden_dim), device=chunks.device, dtype=chunks.dtype)
            return l1, empty_l2
        compute_dtype = torch.float64 if (chunks.dtype == torch.float64 or q_src.dtype == torch.float64) else torch.float32

        q_in = self.q_proj(q_src) if self.q_proj is not None else q_src
        q_heads = q_in.reshape(batch, q_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        q_unit = torch.nn.functional.normalize(q_heads.to(compute_dtype), p=2, dim=-1, eps=self.eps)

        if cached_keys is not None:
            expected_shape = (batch, self.num_heads, num_chunks, self.head_dim)
            if tuple(cached_keys.shape) != expected_shape:
                raise ValueError(f"cached_keys must have shape {expected_shape}, got {tuple(cached_keys.shape)}.")
            k_unit = cached_keys
        else:
            k_unit = self.encode_keys(chunks)

        # Max over query tokens per head preserves minority query tokens without averaging them out.
        scores_hn = torch.matmul(q_unit.to(dtype=k_unit.dtype), k_unit.transpose(-1, -2)).to(compute_dtype).max(dim=2).values
        if self.num_heads > 1:
            scores = self.temperature * (
                torch.logsumexp(scores_hn / self.temperature, dim=1) - math.log(self.num_heads)
            )
        else:
            scores = scores_hn.squeeze(1)

        l1 = self.norm_l1(chunks[:, : min(num_chunks, self.max_l1), :])
        apply_topk = self.use_topk if use_topk is None else bool(use_topk)

        if apply_topk and num_chunks > self.max_l2:
            top_scores, top_idx = torch.topk(scores, self.max_l2, dim=-1)
            gathered = torch.gather(chunks, 1, top_idx.unsqueeze(-1).expand(-1, -1, hidden_dim))
            weights = torch.sigmoid((top_scores - self.threshold) / self.temperature).unsqueeze(-1).to(dtype=gathered.dtype)
            l2 = self.norm_l2(gathered) * weights
        else:
            weights = torch.sigmoid((scores - self.threshold) / self.temperature).unsqueeze(-1).to(dtype=chunks.dtype)
            l2 = self.norm_l2(chunks) * weights
        return l1, l2

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, max_l1={self.max_l1}, max_l2={self.max_l2}, "
            f"num_heads={self.num_heads}, use_projections={self.use_projections}, "
            f"use_topk={self.use_topk}, threshold={self.threshold}, temperature={self.temperature}"
        )


def _validate_continuation_mask(is_continuation: Any, batch: int, device: Any) -> Any:
    if isinstance(is_continuation, torch.Tensor):
        if is_continuation.dtype != torch.bool:
            raise ValueError(f"is_continuation must have dtype torch.bool, got {is_continuation.dtype}.")
        mask = is_continuation.to(device=device)
    else:
        if hasattr(is_continuation, "dtype") and getattr(is_continuation.dtype, "kind", None) != "b":
            raise ValueError(f"is_continuation must be boolean, got dtype {is_continuation.dtype}.")
        if isinstance(is_continuation, (list, tuple)) and len(is_continuation) == 0:
            mask = torch.empty((0,), dtype=torch.bool, device=device)
        else:
            mask = torch.as_tensor(is_continuation, device=device)
            if mask.dtype != torch.bool:
                raise ValueError(f"is_continuation must have boolean values, got {mask.dtype}.")
    if mask.ndim != 1 or int(mask.shape[0]) != batch:
        raise ValueError(f"is_continuation must have shape ({batch},), got {tuple(mask.shape)}.")
    return mask


class CausalMemoryTap(BaseModule):
    """Causal memory tap combining TwoTierMemory, DirectiveGate, SlotCrossAttention, and per-token cross-attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        max_l1: int = 2,
        max_l2: int = 4,
        num_terminals: int = 4,
        slots_per_terminal: int = 2,
        memory_dropout: float = 0.15,
        attention_backend: AttentionBackend = "auto",
        attention_fn: Optional[Callable[..., Any]] = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("CausalMemoryTap requires PyTorch.")
        if dim <= 0 or num_heads <= 0 or dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be positive and divisible by num_heads ({num_heads}).")
        if num_terminals <= 0 or slots_per_terminal <= 0:
            raise ValueError("num_terminals and slots_per_terminal must be > 0.")
        if attention_fn is not None and not callable(attention_fn):
            raise TypeError(f"attention_fn must be callable or None, got {type(attention_fn).__name__}.")
        validated_backend = validate_attention_backend(attention_backend)

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.num_terminals = int(num_terminals)
        self.slots_per_terminal = int(slots_per_terminal)
        self.attention_backend: AttentionBackend = validated_backend
        self.attention_fn = attention_fn
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.memory = TwoTierMemory(
            dim=self.dim, max_l1=max_l1, max_l2=max_l2, num_heads=self.num_heads,
            memory_dropout=memory_dropout, eps=eps,
        )
        self.directive_gate = DirectiveGate(dim=self.dim, eps=eps)
        self.slot_attn = SlotCrossAttention(
            dim=self.dim, num_heads=self.num_heads, num_terminals=self.num_terminals,
            slots_per_terminal=self.slots_per_terminal, attention_backend=validated_backend,
            attention_fn=attention_fn, eps=eps,
        )
        self.term_proj = nn.Linear(self.dim, self.num_terminals * self.dim, bias=False)
        self.read_q_norm = RaNorm(self.dim, eps=eps, elementwise_affine=True, bias=False)
        self.read_q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.read_k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.read_v_proj = nn.Linear(self.dim, self.dim, bias=False)
        # Zero-init residual projection keeps the module an identity map at step 0.
        self.fuse_proj = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.fuse_proj.weight)

    def forward(
        self,
        x: Any,
        past_chunks: Optional[Any] = None,
        *,
        cached_keys: Optional[Any] = None,
        is_continuation: Optional[Any] = None,
    ) -> Any:
        if x.ndim != 3 or int(x.shape[2]) != self.dim:
            raise ValueError(f"x must have shape (B, S, {self.dim}), got {tuple(x.shape)}.")
        batch, seq_len, _ = x.shape
        cont_mask = (
            _validate_continuation_mask(is_continuation, batch, x.device)
            if is_continuation is not None
            else None
        )
        if past_chunks is None:
            return x
        if past_chunks.ndim != 3 or int(past_chunks.shape[0]) != batch or int(past_chunks.shape[2]) != self.dim:
            raise ValueError(
                f"past_chunks must have shape ({batch}, N, {self.dim}), got {tuple(past_chunks.shape)}."
            )
        if cached_keys is not None:
            expected_keys_shape = (batch, self.num_heads, past_chunks.shape[1], self.head_dim)
            if tuple(cached_keys.shape) != expected_keys_shape:
                raise ValueError(f"cached_keys must have shape {expected_keys_shape}, got {tuple(cached_keys.shape)}.")
        if batch == 0 or past_chunks.shape[1] == 0 or seq_len == 0:
            return x
        if (
            not _is_torch_compiling()
            and x.device.type != "meta"
            and past_chunks.device.type != "meta"
            and seq_len > 1
            and past_chunks.data_ptr() != 0
            and past_chunks.data_ptr() == x.data_ptr()
        ):
            raise ValueError("past_chunks must not alias the target sequence x in CausalMemoryTap.")

        # Pre-mask inactive lanes instead of returning early so NaNs or uninitialized values
        # in non-continuing lanes do not corrupt gradients and DDP parameters stay active.
        if cont_mask is not None:
            past_in = torch.where(cont_mask.view(batch, 1, 1), past_chunks, torch.zeros_like(past_chunks))
            keys_in = (
                torch.where(cont_mask.view(batch, 1, 1, 1), cached_keys, torch.zeros_like(cached_keys))
                if cached_keys is not None
                else None
            )
        else:
            past_in = past_chunks
            keys_in = cached_keys

        l1, l2 = self.memory(past_in, cached_keys=keys_in)
        if l1.shape[1] == 0 and l2.shape[1] == 0:
            return x
        mem_ctx = self.directive_gate(torch.cat((l1, l2), dim=1))
        term_base = self.term_proj(past_in[:, -1]).view(batch, self.num_terminals, self.dim)
        slots = self.slot_attn(term_base, mem_ctx)

        # Each token queries past-chunk slots independently; keys and values depend only on past_chunks.
        total_slots = int(slots.shape[1])
        q = self.read_q_proj(self.read_q_norm(x)).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.read_k_proj(slots).view(batch, total_slots, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.read_v_proj(slots).view(batch, total_slots, self.num_heads, self.head_dim).transpose(1, 2)
        readout = dispatch_attention(
            self.attention_backend,
            self.attention_fn,
            q,
            k,
            v,
            attn_mask=None,
            is_causal=False,
            scale=self.scale,
        )
        readout = readout.transpose(1, 2).contiguous().view(batch, seq_len, self.dim)
        delta = self.fuse_proj(readout)
        if cont_mask is not None:
            return torch.where(cont_mask.view(batch, 1, 1), x + delta, x)
        return x + delta

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, num_heads={self.num_heads}, num_terminals={self.num_terminals}, "
            f"slots_per_terminal={self.slots_per_terminal}, backend={self.attention_backend!r}"
        )


__all__ = ["OrthogonalHub", "DirectiveGate", "TwoTierMemory", "CausalMemoryTap", "assert_causal_no_leak"]
