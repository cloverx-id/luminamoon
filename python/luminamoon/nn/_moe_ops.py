"""Internal routing and small-batch decode helpers for RaMoE."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Any, Iterator, Optional, Tuple

from ._compat import _is_torch_compiling, np, torch
from ._simd_ops import _cpu_ra_gated_packed
from .activation import ra_glu, ra_swiglu, ra_tanh
from .softmax import ra_softmax

# Small-batch token count threshold for zero-sync batched GEMM decode (B=1..4, L=1).
SMALL_BATCH_DECODE_MAX_TOKENS = 4
# Cap for per-token bmm under batch-invariant MoE checks; larger M uses fixed-M expert evaluation.
_BATCH_INVARIANT_BMM_MAX_TOKENS = 256
_MOE_TLS = threading.local()


def _is_batch_invariant_moe() -> bool:
    return int(getattr(_MOE_TLS, "depth", 0)) > 0


@contextmanager
def _batch_invariant_moe() -> Iterator[None]:
    # Re-entrant thread-local guard preventing variable-M BLAS/cuBLAS tiling noise during causal probes.
    depth = int(getattr(_MOE_TLS, "depth", 0))
    _MOE_TLS.depth = depth + 1
    try:
        yield
    finally:
        _MOE_TLS.depth = depth


def _can_use_grouped_mm(x: Any, w_gate_up: Any, w_down: Any) -> bool:
    if not (hasattr(torch, "_grouped_mm") and x.is_cuda):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if w_gate_up.dtype != x.dtype or w_down.dtype != x.dtype:
        return False
    if (x.shape[-1] % 8 != 0) or (w_gate_up.shape[-1] % 8 != 0) or (w_down.shape[-1] % 8 != 0):
        return False
    cap = torch.cuda.get_device_capability(x.device)
    # PyTorch native CUTLASS _grouped_mm requires Hopper (sm_90+); sm_80..89 & ROCm use Triton grouped GEMM.
    return cap[0] >= 9


def _sort_routing_indices(top_indices: Any, top_weights: Any, num_experts: int) -> Tuple[Any, Any, Any, Any]:
    flat_experts = top_indices.reshape(-1)
    perm = torch.argsort(flat_experts, stable=True)
    token_indices = torch.div(perm, top_indices.shape[-1], rounding_mode="floor")
    sorted_weights = top_weights.reshape(-1).index_select(0, perm)
    sorted_experts = flat_experts.index_select(0, perm)
    if flat_experts.device.type == "cpu" and not _is_torch_compiling():
        counts = torch.bincount(flat_experts.to(torch.int64), minlength=int(num_experts))
    else:
        counts = torch.zeros((int(num_experts),), device=flat_experts.device, dtype=torch.int64)
        counts.scatter_add_(0, flat_experts.to(torch.int64), torch.ones_like(flat_experts, dtype=torch.int64))
    return token_indices, sorted_weights, counts, sorted_experts


def _small_batch_routed_forward(
    x_2d: Any,
    top_indices: Any,
    top_weights: Any,
    w_gu: Any,
    w_dn: Any,
    b_gu: Optional[Any],
    b_dn: Optional[Any],
    *,
    hidden_features: int,
    expert_type: str,
    b: float,
) -> Any:
    """Zero-sync batched GEMM path for small token counts (e.g. B=1..4 autoregressive decode).

    Avoids argsort, bincount, cumsum, host `.tolist()` syncs, and 64-row grouped-GEMM tile
    padding by gathering the selected top-k expert weights directly into two `torch.bmm` calls,
    keeping tensor shapes static for `torch.compile(fullgraph=True, mode="reduce-overhead")`.
    """
    num_tokens, top_k = top_indices.shape
    flat_idx = top_indices.reshape(-1)
    mk = num_tokens * top_k
    x_sel = x_2d.unsqueeze(1).expand(num_tokens, top_k, -1).reshape(mk, 1, x_2d.shape[-1])
    w_gu_sel = w_gu.index_select(0, flat_idx)
    if w_gu_sel.dtype != x_2d.dtype:
        w_gu_sel = w_gu_sel.to(x_2d.dtype)
    gu = torch.bmm(x_sel, w_gu_sel).squeeze(1)
    if b_gu is not None:
        b_gu_sel = b_gu.index_select(0, flat_idx)
        gu = gu + (b_gu_sel if b_gu_sel.dtype == x_2d.dtype else b_gu_sel.to(x_2d.dtype))

    is_swi = expert_type == "ra_swiglu"
    h = _cpu_ra_gated_packed(gu, b=b, is_swiglu=is_swi)
    if h is None:
        gate, up = gu.split(hidden_features, dim=-1)
        act_fn = ra_swiglu if is_swi else ra_glu
        h = act_fn(gate.contiguous(), up.contiguous(), b=b)

    w_dn_sel = w_dn.index_select(0, flat_idx)
    if w_dn_sel.dtype != h.dtype:
        w_dn_sel = w_dn_sel.to(h.dtype)
    out_k = torch.bmm(h.unsqueeze(1), w_dn_sel).squeeze(1)
    if b_dn is not None:
        b_dn_sel = b_dn.index_select(0, flat_idx)
        out_k = out_k + (b_dn_sel if b_dn_sel.dtype == out_k.dtype else b_dn_sel.to(out_k.dtype))

    weights = top_weights.to(out_k.dtype).reshape(num_tokens, top_k, 1)
    return (out_k.reshape(num_tokens, top_k, -1) * weights).sum(dim=1)


def _normalize_router_gate(router_gate: str) -> str:
    rg = router_gate.strip().lower().replace("-", "_")
    if rg in ("ra_softmax", "rasoftmax"):
        return "ra_softmax"
    if rg in ("ra_sigmoid", "rasigmoid"):
        return "ra_sigmoid"
    raise ValueError(f"Unsupported router_gate '{router_gate}'. Expected 'ra_softmax' or 'ra_sigmoid'.")


def _route_tokens_torch(
    router_logits: Any,
    *,
    top_k: int,
    ra_scale: float,
    router_gate: str,
    expert_bias: Optional[Any],
) -> Tuple[Any, Any, Optional[Any]]:
    """Computes `(top_indices, top_weights, full_probs)` for `ra_softmax` or `ra_sigmoid`."""
    if router_gate == "ra_sigmoid":
        scores = 0.5 * (1.0 + ra_tanh(router_logits, b=1.0))
        sel = scores + expert_bias.to(scores.dtype) if expert_bias is not None else scores
        top_indices = torch.topk(sel, k=top_k, dim=-1).indices
        sel_scores = scores.gather(dim=-1, index=top_indices)
        if top_k == 1:
            top_weights = sel_scores
        else:
            denom = sel_scores.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            top_weights = sel_scores / denom
        return top_indices, top_weights, scores

    if expert_bias is not None:
        full_probs = ra_softmax(router_logits, dim=-1, scale=ra_scale)
        sel = full_probs + expert_bias.to(full_probs.dtype)
        top_indices = torch.topk(sel, k=top_k, dim=-1).indices
        if top_k == 1:
            top_weights = full_probs.gather(dim=-1, index=top_indices)
        else:
            top_vals = router_logits.gather(dim=-1, index=top_indices)
            top_weights = ra_softmax(top_vals, dim=-1, scale=ra_scale)
        return top_indices, top_weights, full_probs

    top_vals, top_indices = torch.topk(router_logits, k=top_k, dim=-1)
    if top_k == 1:
        full_probs = ra_softmax(router_logits, dim=-1, scale=ra_scale)
        top_weights = full_probs.gather(dim=-1, index=top_indices)
        return top_indices, top_weights, full_probs
    return top_indices, ra_softmax(top_vals, dim=-1, scale=ra_scale), None


def _route_tokens_np(
    router_logits: Any,
    *,
    top_k: int,
    ra_scale: float,
    router_gate: str,
    expert_bias: Optional[Any],
) -> Tuple[Any, Any, Any]:
    """NumPy parity counterpart of `_route_tokens_torch` returning `(top_indices, top_weights, full_probs)`."""
    if router_gate == "ra_sigmoid":
        scores = np.asarray(0.5 * (1.0 + ra_tanh(router_logits, b=1.0)), dtype=np.float32)
        sel = scores + expert_bias if expert_bias is not None else scores
    elif expert_bias is not None:
        scores = np.asarray(ra_softmax(router_logits, dim=-1, scale=ra_scale), dtype=np.float32)
        sel = scores + expert_bias
    else:
        scores = None
        sel = router_logits

    top_indices = np.argsort(-sel, axis=-1, kind="stable")[:, :top_k]

    if router_gate == "ra_sigmoid":
        assert scores is not None
        sel_scores = np.take_along_axis(scores, top_indices, axis=-1)
        if top_k == 1:
            top_weights = sel_scores
        else:
            denom = np.maximum(np.sum(sel_scores, axis=-1, keepdims=True), np.float32(1e-8))
            top_weights = sel_scores / denom
        return top_indices, top_weights.astype(np.float32), scores

    full_probs = (
        scores
        if scores is not None
        else np.asarray(ra_softmax(router_logits, dim=-1, scale=ra_scale), dtype=np.float32)
    )
    if top_k == 1:
        top_weights = np.take_along_axis(full_probs, top_indices, axis=-1)
    else:
        top_vals = np.take_along_axis(router_logits, top_indices, axis=-1)
        top_weights = np.asarray(ra_softmax(top_vals, dim=-1, scale=ra_scale), dtype=np.float32)
    return top_indices, top_weights.astype(np.float32), full_probs


def _expert_counts_torch(top_indices: Any, num_experts: int) -> Any:
    flat_indices = top_indices.reshape(-1).to(torch.int64)
    if flat_indices.device.type == "cpu" and not _is_torch_compiling():
        return torch.bincount(flat_indices, minlength=num_experts)
    counts = torch.zeros((num_experts,), device=flat_indices.device, dtype=torch.int64)
    counts.scatter_add_(0, flat_indices, torch.ones_like(flat_indices, dtype=torch.int64))
    return counts


def _apply_expert_bias_update_torch(
    expert_bias: Any,
    counts: Any,
    *,
    num_experts: int,
    router_gate: str,
    bias_update_speed: float,
) -> None:
    if not isinstance(counts, torch.Tensor):
        counts_t = torch.as_tensor(counts, device=expert_bias.device, dtype=torch.float32)
    else:
        counts_t = counts.to(device=expert_bias.device, dtype=torch.float32)
    if counts_t.ndim != 1 or counts_t.shape[0] != num_experts:
        raise ValueError(
            f"counts must be a 1D sequence/tensor of length {num_experts}, got shape {tuple(counts_t.shape)}."
        )
    if bias_update_speed == 0.0:
        return
    with torch.no_grad():
        total = counts_t.sum()
        valid = torch.isfinite(counts_t).all() & (total > 0.0)
        safe_counts = torch.where(valid, counts_t, torch.zeros_like(counts_t))
        safe_total = torch.where(valid, total, torch.ones_like(total))
        avg_load = safe_total / float(num_experts)
        load_err = avg_load - safe_counts
        if router_gate == "ra_sigmoid":
            delta = torch.sign(load_err) * float(bias_update_speed)
        else:
            delta = (load_err / avg_load.clamp_min(1.0)) * float(bias_update_speed)
        expert_bias.add_(torch.where(valid, delta, torch.zeros_like(delta)))


def _apply_expert_bias_update_np(
    expert_bias: Any,
    counts: Any,
    *,
    num_experts: int,
    router_gate: str,
    bias_update_speed: float,
) -> None:
    counts_f = np.asarray(counts, dtype=np.float32)
    if counts_f.ndim != 1 or counts_f.shape[0] != num_experts:
        raise ValueError(
            f"counts must be a 1D sequence/array of length {num_experts}, got shape {counts_f.shape}."
        )
    if bias_update_speed == 0.0:
        return
    if not bool(np.isfinite(counts_f).all()):
        return
    total = float(np.sum(counts_f))
    if not (total > 0.0):
        return
    avg_load = np.float32(total / float(num_experts))
    load_err = avg_load - counts_f
    if router_gate == "ra_sigmoid":
        delta = np.sign(load_err) * np.float32(bias_update_speed)
    else:
        delta = (load_err / max(float(avg_load), 1.0)) * np.float32(bias_update_speed)
    expert_bias += delta.astype(np.float32)


def _forward_ramoe_numpy(moe: Any, x: Any, *, ret_aux: bool) -> Any:
    """NumPy forward implementation for `RaMoE`."""
    x_np = np.asarray(x, dtype=np.float32)
    orig_shape = x_np.shape
    if x_np.ndim < 2 or orig_shape[-1] != moe.in_features:
        raise ValueError(
            f"Expected input array with shape (..., {moe.in_features}), got {orig_shape}."
        )
    x_2d = x_np.reshape(-1, moe.in_features)
    m_rows = x_2d.shape[0]
    out_shape = orig_shape[:-1] + (moe.out_features,)

    if m_rows == 0:
        empty_out = np.empty(out_shape, dtype=np.float32)
        moe.last_aux_loss = np.float32(0.0)
        return (empty_out, moe.last_aux_loss) if ret_aux else empty_out

    r_w = moe.router_weight if hasattr(moe, "router_weight") else moe.router.weight.detach().cpu().numpy()
    router_logits = x_2d @ r_w.T
    if moe.router_logit_bound is not None:
        router_logits = ra_tanh(router_logits, b=moe.router_logit_bound)
    eb_np = (
        moe.expert_bias.detach().cpu().numpy()
        if (torch is not None and isinstance(moe.expert_bias, torch.Tensor))
        else moe.expert_bias
    )
    top_indices, top_weights, router_probs = _route_tokens_np(
        router_logits,
        top_k=moe.top_k,
        ra_scale=moe.ra_scale,
        router_gate=moe.router_gate,
        expert_bias=eb_np,
    )

    flat_experts = top_indices.reshape(-1)
    flat_weights = top_weights.reshape(-1)
    perm = np.argsort(flat_experts, kind="stable")
    token_indices = perm // moe.top_k
    permuted_x = x_2d[token_indices]
    sorted_weights = flat_weights[perm]
    counts = np.bincount(flat_experts, minlength=moe.num_experts)

    permuted_out = np.zeros((permuted_x.shape[0], moe.out_features), dtype=np.float32)
    offset = 0
    for e_idx, count in enumerate(counts.tolist()):
        if count > 0:
            end = offset + count
            permuted_out[offset:end] = moe.eval_expert(e_idx, permuted_x[offset:end])
            offset = end

    permuted_out = permuted_out * sorted_weights[:, None]
    out_2d = np.zeros((m_rows, moe.out_features), dtype=np.float32)
    np.add.at(out_2d, token_indices, permuted_out)

    if moe.shared_experts is not None:
        for shared_exp in moe.shared_experts:
            out_2d = out_2d + shared_exp(x_2d)

    if isinstance(moe.expert_bias, np.ndarray) and getattr(moe, "training", False):
        moe.update_expert_bias(counts)

    if moe.router_gate == "ra_sigmoid":
        aux_probs = router_probs / np.maximum(np.sum(router_probs, axis=-1, keepdims=True), np.float32(1e-8))
    else:
        aux_probs = router_probs
    mean_prob = np.mean(aux_probs, axis=0)
    frac = counts.astype(np.float32) / float(max(1, flat_experts.size))
    aux_np = np.float32(moe.num_experts * moe.aux_loss_coef * np.sum(mean_prob * frac))
    moe.last_aux_loss = aux_np
    out = out_2d.reshape(out_shape)
    return (out, aux_np) if ret_aux else out
