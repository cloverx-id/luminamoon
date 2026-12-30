"""SM-aware 1D and 2D-tiled cuBLAS + fused Triton score hybrid for Flash-RaAttention.

On CUDA GPUs where Triton ``tl.dot`` lowers to scalar FMA instead of hardware
Tensor Core MMA instructions (such as compute capability < 8.0 under Triton 3.x),
pairing cuBLAS GEMMs with fused Triton rational-softmax score kernels uses hardware
Tensor Core GEMMs for arbitrary sequence lengths while bounding score memory to a
single ``(Q_chunk, K_chunk)`` tile and skipping disjoint ``doc_ids`` tiles.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ._attn_hybrid_kernels import (
    _hybrid_launch_params,
    _ra_hybrid_scores_bwd_kernel,
    _ra_hybrid_scores_bwd_tile_kernel,
    _ra_hybrid_scores_fwd_kernel,
    _ra_hybrid_scores_max_tile_kernel,
    _ra_hybrid_scores_phi_tile_kernel,
)
from ._base import HAS_TRITON, _HAS_TORCH, _dev_idx, torch, triton

_HYBRID_1D_MAX_NK: int = 4096
_HYBRID_Q_CHUNK: int = 256
_HYBRID_K_CHUNK: int = 2048
_HYBRID_DOC_K_CHUNK: int = 1024
_USE_HYBRID_CACHE: dict[int, bool] = {}


def should_use_hybrid_ra_attention(
    device: Any,
    N_K: int,
    *,
    has_decay: bool,
    return_block_mask: bool,
) -> bool:
    """Return True when the cuBLAS + fused Triton score hybrid should be used on this GPU."""
    if not (HAS_TRITON and _HAS_TORCH and _ra_hybrid_scores_fwd_kernel is not None):
        return False
    if has_decay or return_block_mask or N_K <= 0:
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    idx = _dev_idx(device)
    cached = _USE_HYBRID_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        major, _minor = torch.cuda.get_device_capability(idx)
        # Triton 3.x lowers tl.dot to scalar FMA (mma.sync=0) on CUDA compute capability < 8.0.
        use_hybrid = int(major) < 8
    except Exception:
        use_hybrid = False
    _USE_HYBRID_CACHE[idx] = use_hybrid
    return use_hybrid


def _compute_doc_chunk_bounds(doc_c: Any, chunk_size: int) -> Tuple[list[int], list[int]]:
    """Compute batch-wide `(min_pos_doc_id, max_pos_doc_id)` per chunk via one small host transfer."""
    B, N = doc_c.shape
    n_chunks = (N + chunk_size - 1) // chunk_size
    pad_len = n_chunks * chunk_size - N
    if pad_len > 0:
        pad = torch.zeros((B, pad_len), device=doc_c.device, dtype=doc_c.dtype)
        padded = torch.cat([doc_c, pad], dim=1)
    else:
        padded = doc_c
    views = padded.view(B, n_chunks, chunk_size)
    maxs = views.amax(dim=(0, 2))
    pos_or_inf = torch.where(views > 0, views, 2_147_483_647)
    mins = torch.where(maxs > 0, pos_or_inf.amin(dim=(0, 2)), 0)
    packed = torch.stack([mins, maxs], dim=0).cpu().tolist()
    return packed[0], packed[1]


def _resolve_active_k_tiles(
    qi: int,
    qe: int,
    N_K: int,
    *,
    is_causal: bool,
    has_doc: bool,
    k_chunk: int,
    q_mins: list[int],
    q_maxs: list[int],
    k_mins: list[int],
    k_maxs: list[int],
) -> Tuple[list[Tuple[int, int]], bool, int, int]:
    """Return `(active_tiles, use_single_pass_1d, k_lo, k_hi)` for one Q-chunk."""
    k_lim = min(N_K, qe) if is_causal else N_K
    if k_lim <= 0:
        return [], False, 0, 0
    if not has_doc:
        if k_lim <= _HYBRID_1D_MAX_NK:
            return [(0, k_lim)], True, 0, k_lim
        tiles = [(ks, min(k_lim, ks + k_chunk)) for ks in range(0, k_lim, k_chunk)]
        return tiles, False, 0, k_lim

    q_max = q_maxs[qi]
    if q_max <= 0:
        return [], False, 0, 0
    q_min = q_mins[qi]
    tiles = []
    active_len = 0
    for ki, ks in enumerate(range(0, k_lim, k_chunk)):
        ke = min(k_lim, ks + k_chunk)
        k_max = k_maxs[ki]
        if k_max <= 0 or q_max < k_mins[ki] or q_min > k_max:
            continue
        tiles.append((ks, ke))
        active_len += ke - ks
    if not tiles:
        return [], False, 0, 0
    k_lo, k_hi = tiles[0][0], tiles[-1][1]
    span = k_hi - k_lo
    use_1d = span <= _HYBRID_1D_MAX_NK and span <= 2 * active_len
    return tiles, use_1d, k_lo, k_hi


def triton_hybrid_ra_attention_fwd(
    q: Any,
    k: Any,
    v: Any,
    *,
    is_causal: bool,
    sm_scale: float,
    ra_scale: float,
    doc_ids: Optional[Any],
) -> Tuple[Any, Any, Any, Any]:
    """1D/2D-tiled cuBLAS + fused Triton score forward pass with doc_ids tile skipping."""
    B, H, N_Q, D = q.shape
    H_KV, N_K = k.shape[1], k.shape[2]
    group = H // H_KV
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()

    has_doc = doc_ids is not None
    if has_doc:
        doc_c = (
            doc_ids
            if (doc_ids.dtype == torch.int32 and doc_ids.is_contiguous())
            else doc_ids.to(torch.int32).contiguous()
        )
        stride_db = doc_c.stride(0)
    else:
        doc_c = q_c
        stride_db = 0

    out = torch.empty_like(q_c)
    m_all = torch.empty((B, H, N_Q), device=q_c.device, dtype=torch.float32)
    l_all = torch.empty((B, H, N_Q), device=q_c.device, dtype=torch.float32)
    idx_all = torch.empty((B, H, N_Q), device=q_c.device, dtype=torch.int32)

    bh_kv = B * H_KV
    q4 = q_c.view(bh_kv, group, N_Q, D)
    o4 = out.view(bh_kv, group, N_Q, D)
    k3 = k_c.view(bh_kv, N_K, D)
    v3 = v_c.view(bh_kv, N_K, D)
    q_chunk = _HYBRID_Q_CHUNK
    k_chunk = _HYBRID_DOC_K_CHUNK if has_doc else _HYBRID_K_CHUNK

    q_mins, q_maxs = _compute_doc_chunk_bounds(doc_c, q_chunk) if has_doc else ([], [])
    k_mins, k_maxs = _compute_doc_chunk_bounds(doc_c, k_chunk) if has_doc else ([], [])

    for qi, qs in enumerate(range(0, N_Q, q_chunk)):
        qe = min(N_Q, qs + q_chunk)
        q_len = qe - qs
        tiles, use_1d, k_lo, k_hi = _resolve_active_k_tiles(
            qi, qe, N_K,
            is_causal=bool(is_causal), has_doc=has_doc, k_chunk=k_chunk,
            q_mins=q_mins, q_maxs=q_maxs, k_mins=k_mins, k_maxs=k_maxs,
        )
        if not tiles:
            o4[:, :, qs:qe, :].zero_()
            m_all[:, :, qs:qe].fill_(-float("inf"))
            l_all[:, :, qs:qe].fill_(1.0)
            idx_all[:, :, qs:qe].fill_(N_K)
            continue

        q_sl = (
            q4[:, :, qs:qe, :].contiguous().view(bh_kv, group * q_len, D)
            if group > 1
            else q4[:, 0, qs:qe, :]
        )
        n_rows = B * H * q_len

        if use_1d:
            k_len = k_hi - k_lo
            scores = torch.bmm(q_sl, k3[:, k_lo:k_hi, :].transpose(1, 2))
            bn, even_n, nw, rpcta = _hybrid_launch_params(k_len)
            _ra_hybrid_scores_fwd_kernel[(triton.cdiv(n_rows, rpcta),)](
                scores, m_all, l_all, idx_all, doc_c, stride_db,
                n_rows, H, q_len, N_Q, k_len, N_K, qs, k_lo,
                sm_scale=float(sm_scale), ra_scale=float(ra_scale),
                IS_CAUSAL=bool(is_causal), HAS_DOC_IDS=has_doc,
                EVEN_N=even_n, BLOCK_N=bn, ROWS_PER_CTA=rpcta,
                num_warps=nw, enable_fp_fusion=True,
            )
            if group == 1:
                torch.bmm(scores, v3[:, k_lo:k_hi, :], out=o4[:, 0, qs:qe, :])
            else:
                o_sl = torch.bmm(scores, v3[:, k_lo:k_hi, :])
                o4[:, :, qs:qe, :].copy_(o_sl.view(bh_kv, group, q_len, D))
            continue

        # 2D-tiled 2-pass forward: Pass 1 finds global (m, m_idx), Pass 2 accumulates phi @ V in FP32.
        m_q = torch.full((B, H, q_len), -float("inf"), device=q_c.device, dtype=torch.float32)
        idx_q = torch.full((B, H, q_len), N_K, device=q_c.device, dtype=torch.int32)
        for ks, ke in tiles:
            k_len = ke - ks
            scores = torch.bmm(q_sl, k3[:, ks:ke, :].transpose(1, 2))
            bn, even_n, nw, rpcta = _hybrid_launch_params(k_len)
            _ra_hybrid_scores_max_tile_kernel[(triton.cdiv(n_rows, rpcta),)](
                scores, m_q, idx_q, doc_c, stride_db,
                n_rows, H, q_len, k_len, qs, ks,
                sm_scale=float(sm_scale),
                IS_CAUSAL=bool(is_causal), HAS_DOC_IDS=has_doc,
                EVEN_N=even_n, BLOCK_N=bn, ROWS_PER_CTA=rpcta,
                num_warps=nw, enable_fp_fusion=True,
            )

        l_q = torch.zeros((B, H, q_len), device=q_c.device, dtype=torch.float32)
        tile_l_q = torch.empty((B, H, q_len), device=q_c.device, dtype=torch.float32)
        o_acc = torch.zeros((bh_kv, group * q_len, D), device=q_c.device, dtype=torch.float32)
        for ks, ke in tiles:
            k_len = ke - ks
            scores = torch.bmm(q_sl, k3[:, ks:ke, :].transpose(1, 2))
            bn, even_n, nw, rpcta = _hybrid_launch_params(k_len)
            _ra_hybrid_scores_phi_tile_kernel[(triton.cdiv(n_rows, rpcta),)](
                scores, m_q, l_q, tile_l_q, doc_c, stride_db,
                n_rows, H, q_len, k_len, qs, ks,
                sm_scale=float(sm_scale), ra_scale=float(ra_scale),
                IS_CAUSAL=bool(is_causal), HAS_DOC_IDS=has_doc,
                EVEN_N=even_n, BLOCK_N=bn, ROWS_PER_CTA=rpcta,
                num_warps=nw, enable_fp_fusion=True,
            )
            # Tile rows are normalized to sum to 1 before FP16 bmm so large V values cannot overflow FP16.
            o_acc.add_(
                torch.bmm(scores, v3[:, ks:ke, :]).to(torch.float32)
                * tile_l_q.view(bh_kv, group * q_len, 1)
            )

        safe_l = torch.where(l_q > 0.0, l_q, 1.0)
        o_fin = (o_acc.view(B, H, q_len, D) / safe_l.unsqueeze(-1)).to(q_c.dtype)
        o4[:, :, qs:qe, :].copy_(o_fin.view(bh_kv, group, q_len, D))
        m_all[:, :, qs:qe].copy_(m_q)
        l_all[:, :, qs:qe].copy_(safe_l)
        idx_all[:, :, qs:qe].copy_(torch.where(m_q > -float("inf"), idx_q, N_K))

    return out, m_all, l_all, idx_all


def triton_hybrid_ra_attention_bwd(
    grad_out: Any,
    q: Any,
    k: Any,
    v: Any,
    out: Any,
    m: Any,
    l: Any,
    m_idx: Any,
    *,
    is_causal: bool,
    sm_scale: float,
    ra_scale: float,
    doc_ids: Optional[Any],
    preprocess_kernel: Any = None,
) -> Tuple[Any, Any, Any]:
    """1D/2D-tiled single-pass cuBLAS + fused Triton score backward pass with single-column m_idx correction."""
    B, H, N_Q, D = q.shape
    H_KV, N_K = k.shape[1], k.shape[2]
    group = H // H_KV
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()
    do_in = grad_out if grad_out.dtype == q_c.dtype else grad_out.to(q_c.dtype)
    do_c = do_in if do_in.is_contiguous() else do_in.contiguous()
    out_c = out if out.is_contiguous() else out.contiguous()
    m_c = m if m.is_contiguous() else m.contiguous()
    l_c = l if l.is_contiguous() else l.contiguous()
    idx_c = m_idx if m_idx.is_contiguous() else m_idx.contiguous()

    has_doc = doc_ids is not None
    if has_doc:
        doc_c = (
            doc_ids
            if (doc_ids.dtype == torch.int32 and doc_ids.is_contiguous())
            else doc_ids.to(torch.int32).contiguous()
        )
        stride_db = doc_c.stride(0)
    else:
        doc_c = q_c
        stride_db = 0

    if preprocess_kernel is not None:
        d_all = torch.empty((B, H, N_Q), device=q_c.device, dtype=torch.float32)
        block_d = max(16, triton.next_power_of_2(D))
        preprocess_kernel[(B * H, triton.cdiv(N_Q, 64))](
            do_c, out_c, d_all,
            do_c.stride(0), do_c.stride(1), do_c.stride(2),
            out_c.stride(0), out_c.stride(1), out_c.stride(2),
            H, N_Q, HEAD_DIM=D, BLOCK_D=block_d, EVEN_D=(D == block_d),
            BLOCK_M=64, num_warps=4, enable_fp_fusion=True,
        )
    else:
        d_all = (do_c.to(torch.float32) * out_c.to(torch.float32)).sum(dim=-1).contiguous()

    dq = torch.empty_like(q_c)
    use_fp32_accum = N_K > _HYBRID_1D_MAX_NK
    dk_buf = torch.zeros((B, H_KV, N_K, D), device=k_c.device, dtype=torch.float32 if use_fp32_accum else k_c.dtype)
    dv_buf = torch.zeros((B, H_KV, N_K, D), device=v_c.device, dtype=torch.float32 if use_fp32_accum else v_c.dtype)

    bh_kv = B * H_KV
    q4 = q_c.view(bh_kv, group, N_Q, D)
    do4 = do_c.view(bh_kv, group, N_Q, D)
    dq4 = dq.view(bh_kv, group, N_Q, D)
    k3 = k_c.view(bh_kv, N_K, D)
    v3 = v_c.view(bh_kv, N_K, D)
    dk3 = dk_buf.view(bh_kv, N_K, D)
    dv3 = dv_buf.view(bh_kv, N_K, D)
    k_exp = k3.view(B, H_KV, 1, N_K, D).expand(B, H_KV, group, N_K, D)
    q_chunk = _HYBRID_Q_CHUNK
    k_chunk = _HYBRID_DOC_K_CHUNK if has_doc else _HYBRID_K_CHUNK

    q_mins, q_maxs = _compute_doc_chunk_bounds(doc_c, q_chunk) if has_doc else ([], [])
    k_mins, k_maxs = _compute_doc_chunk_bounds(doc_c, k_chunk) if has_doc else ([], [])

    for qi, qs in enumerate(range(0, N_Q, q_chunk)):
        qe = min(N_Q, qs + q_chunk)
        q_len = qe - qs
        tiles, use_1d, k_lo, k_hi = _resolve_active_k_tiles(
            qi, qe, N_K,
            is_causal=bool(is_causal), has_doc=has_doc, k_chunk=k_chunk,
            q_mins=q_mins, q_maxs=q_maxs, k_mins=k_mins, k_maxs=k_maxs,
        )
        if not tiles:
            dq4[:, :, qs:qe, :].zero_()
            continue

        q_sl = (
            q4[:, :, qs:qe, :].contiguous().view(bh_kv, group * q_len, D)
            if group > 1
            else q4[:, 0, qs:qe, :]
        )
        do_sl = (
            do4[:, :, qs:qe, :].contiguous().view(bh_kv, group * q_len, D)
            if group > 1
            else do4[:, 0, qs:qe, :]
        )
        n_rows = B * H * q_len

        if use_1d:
            k_len = k_hi - k_lo
            k_sl = k3[:, k_lo:k_hi, :]
            v_sl = v3[:, k_lo:k_hi, :]
            scores = torch.bmm(q_sl, k_sl.transpose(1, 2))
            dp = torch.bmm(do_sl, v_sl.transpose(1, 2))
            bn, even_n, nw, rpcta = _hybrid_launch_params(k_len)
            _ra_hybrid_scores_bwd_kernel[(triton.cdiv(n_rows, rpcta),)](
                scores, dp, m_c, l_c, idx_c, d_all, doc_c, stride_db,
                n_rows, H, q_len, N_Q, k_len, qs, k_lo,
                sm_scale=float(sm_scale), ra_scale=float(ra_scale),
                IS_CAUSAL=bool(is_causal), HAS_DOC_IDS=has_doc,
                EVEN_N=even_n, BLOCK_N=bn, ROWS_PER_CTA=rpcta,
                num_warps=nw, enable_fp_fusion=True,
            )
            if group == 1:
                torch.bmm(dp, k_sl, out=dq4[:, 0, qs:qe, :])
            else:
                dq4[:, :, qs:qe, :].copy_(torch.bmm(dp, k_sl).view(bh_kv, group, q_len, D))
            if use_fp32_accum:
                dv3[:, k_lo:k_hi, :].add_(torch.bmm(scores.transpose(1, 2), do_sl).to(torch.float32))
                dk3[:, k_lo:k_hi, :].add_(torch.bmm(dp.transpose(1, 2), q_sl).to(torch.float32))
            else:
                dv3[:, k_lo:k_hi, :].baddbmm_(scores.transpose(1, 2), do_sl)
                dk3[:, k_lo:k_hi, :].baddbmm_(dp.transpose(1, 2), q_sl)
            continue

        # 2D-tiled single-pass backward + O(Q_chunk) single-column m_idx correction.
        dq_acc = torch.zeros((bh_kv, group * q_len, D), device=q_c.device, dtype=torch.float32)
        c_chunk = torch.zeros((B, H, q_len), device=q_c.device, dtype=torch.float32)
        for ks, ke in tiles:
            k_len = ke - ks
            k_sl = k3[:, ks:ke, :]
            v_sl = v3[:, ks:ke, :]
            scores = torch.bmm(q_sl, k_sl.transpose(1, 2))
            dp = torch.bmm(do_sl, v_sl.transpose(1, 2))
            bn, even_n, nw, rpcta = _hybrid_launch_params(k_len)
            _ra_hybrid_scores_bwd_tile_kernel[(triton.cdiv(n_rows, rpcta),)](
                scores, dp, m_c, l_c, d_all, c_chunk, doc_c, stride_db,
                n_rows, H, q_len, N_Q, k_len, qs, ks,
                sm_scale=float(sm_scale), ra_scale=float(ra_scale),
                IS_CAUSAL=bool(is_causal), HAS_DOC_IDS=has_doc,
                EVEN_N=even_n, BLOCK_N=bn, ROWS_PER_CTA=rpcta,
                num_warps=nw, enable_fp_fusion=True,
            )
            dq_acc.add_(torch.bmm(dp, k_sl).to(torch.float32))
            if use_fp32_accum:
                dv3[:, ks:ke, :].add_(torch.bmm(scores.transpose(1, 2), do_sl).to(torch.float32))
                dk3[:, ks:ke, :].add_(torch.bmm(dp.transpose(1, 2), q_sl).to(torch.float32))
            else:
                dv3[:, ks:ke, :].baddbmm_(scores.transpose(1, 2), do_sl)
                dk3[:, ks:ke, :].baddbmm_(dp.transpose(1, 2), q_sl)

        idx_q = idx_c[:, :, qs:qe]
        valid_m = (idx_q >= 0) & (idx_q < N_K)
        c_eff = torch.where(valid_m, c_chunk, 0.0)
        safe_idx = idx_q.clamp(0, N_K - 1).to(torch.int64)

        k_gath = k_exp.gather(
            dim=3,
            index=safe_idx.view(B, H_KV, group, q_len, 1).expand(-1, -1, -1, -1, D),
        )
        dq_5d = dq_acc.view(B, H_KV, group, q_len, D) - c_eff.view(B, H_KV, group, q_len, 1) * k_gath.to(torch.float32)
        dq4[:, :, qs:qe, :].copy_(dq_5d.to(q_c.dtype).view(bh_kv, group, q_len, D))

        q_5d = q_sl.reshape(B, H_KV, group, q_len, D)
        dk_sub = -(c_eff.view(B, H_KV, group, q_len, 1) * q_5d.to(torch.float32)).reshape(bh_kv, group * q_len, D)
        dk3.scatter_add_(
            dim=1,
            index=safe_idx.reshape(bh_kv, group * q_len, 1).expand(-1, -1, D),
            src=dk_sub if use_fp32_accum else dk_sub.to(dk3.dtype),
        )

    dk = dk_buf.to(k_c.dtype) if use_fp32_accum else dk_buf
    dv = dv_buf.to(v_c.dtype) if use_fp32_accum else dv_buf
    return dq, dk, dv


__all__ = [
    "should_use_hybrid_ra_attention",
    "triton_hybrid_ra_attention_bwd",
    "triton_hybrid_ra_attention_fwd",
]
