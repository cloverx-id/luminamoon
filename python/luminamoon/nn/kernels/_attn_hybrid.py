"""SM-aware cuBLAS + fused Triton score hybrid for Flash-RaAttention.

On CUDA GPUs where Triton ``tl.dot`` lowers to scalar FMA instead of hardware
Tensor Core MMA instructions (such as compute capability < 8.0 under Triton 3.x),
pairing cuBLAS GEMMs with single-pass fused Triton rational-softmax score kernels
and causal upper-triangle Q-chunking uses hardware GEMM paths while keeping peak
score memory bounded to a single Q-chunk.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

from ._base import HAS_TRITON, _HAS_TORCH, _dev_idx, tl, torch, triton

_HYBRID_MAX_NK: int = 4096
_HYBRID_Q_CHUNK: int = 256
_USE_HYBRID_CACHE: dict[int, bool] = {}

if TYPE_CHECKING:
    _ra_hybrid_scores_fwd_kernel: Any = None
    _ra_hybrid_scores_bwd_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _ra_hybrid_scores_fwd_kernel(
        scores_ptr,
        m_ptr,
        l_ptr,
        m_idx_ptr,
        doc_ids_ptr,
        stride_db,
        n_rows,
        H_Q,
        Q_LEN,
        N_Q_TOT,
        N_K,
        q_start,
        sm_scale: tl.constexpr,
        ra_scale: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask_c = cols < N_K
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row = row_base + r
            if row < n_rows:
                off = row.to(tl.int64) * N_K
                bh = row // Q_LEN
                q_local = row - bh * Q_LEN
                q_pos = q_start + q_local
                stat_idx = bh.to(tl.int64) * N_Q_TOT + q_pos

                s = (
                    tl.load(scores_ptr + off + cols).to(tl.float32)
                    if EVEN_N
                    else tl.load(scores_ptr + off + cols, mask=mask_c, other=-float("inf")).to(tl.float32)
                ) * sm_scale

                valid = (cols < N_K)
                if IS_CAUSAL:
                    valid = valid & (cols <= q_pos)
                if HAS_DOC_IDS:
                    b_idx = (bh // H_Q).to(tl.int64)
                    doc_base = doc_ids_ptr + b_idx * stride_db
                    doc_q = tl.load(doc_base + q_pos)
                    doc_k = tl.load(doc_base + cols, mask=mask_c, other=0)
                    valid = valid & (doc_q == doc_k) & (doc_q > 0)
                if IS_CAUSAL or HAS_DOC_IDS or (not EVEN_N):
                    s = tl.where(valid, s, -float("inf"))

                s_safe = tl.where(s == s, s, -float("inf"))
                max_s, max_idx = tl.max(s_safe, axis=0, return_indices=True, return_indices_tie_break_left=True)
                finite = valid & (s > -float("inf")) & (s < float("inf"))
                delta = tl.where(finite, tl.where(s == max_s, 0.0, max_s - s), float("inf"))
                u = delta * ra_scale
                q_r = tl.where(finite, tl.maximum(1.0 - u, 0.0) / (1.0 + u), 0.0)
                q2 = q_r * q_r
                q4 = q2 * q2
                phi = tl.where(finite, q4 * q4, 0.0)
                sum_phi = tl.sum(phi, axis=0)
                safe_l = tl.where(sum_phi > 0.0, sum_phi, 1.0)
                inv_l = 1.0 / safe_l
                if EVEN_N:
                    tl.store(scores_ptr + off + cols, phi * inv_l)
                else:
                    tl.store(scores_ptr + off + cols, phi * inv_l, mask=mask_c)
                tl.store(m_ptr + stat_idx, max_s)
                tl.store(l_ptr + stat_idx, safe_l)
                tl.store(m_idx_ptr + stat_idx, tl.where(max_s > -float("inf"), max_idx.to(tl.int32), N_K))

    @triton.jit
    def _ra_hybrid_scores_bwd_kernel(
        scores_ptr,
        dp_ptr,
        m_ptr,
        l_ptr,
        m_idx_ptr,
        d_ptr,
        doc_ids_ptr,
        stride_db,
        n_rows,
        H_Q,
        Q_LEN,
        N_Q_TOT,
        N_K,
        q_start,
        sm_scale: tl.constexpr,
        ra_scale: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask_c = cols < N_K
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row = row_base + r
            if row < n_rows:
                off = row.to(tl.int64) * N_K
                bh = row // Q_LEN
                q_local = row - bh * Q_LEN
                q_pos = q_start + q_local
                stat_idx = bh.to(tl.int64) * N_Q_TOT + q_pos

                if EVEN_N:
                    s = tl.load(scores_ptr + off + cols).to(tl.float32) * sm_scale
                    dp = tl.load(dp_ptr + off + cols).to(tl.float32)
                else:
                    s = tl.load(scores_ptr + off + cols, mask=mask_c, other=-float("inf")).to(tl.float32) * sm_scale
                    dp = tl.load(dp_ptr + off + cols, mask=mask_c, other=0.0).to(tl.float32)
                m_val = tl.load(m_ptr + stat_idx).to(tl.float32)
                l_val = tl.load(l_ptr + stat_idx).to(tl.float32)
                m_idx = tl.load(m_idx_ptr + stat_idx).to(tl.int32)
                d_val = tl.load(d_ptr + stat_idx).to(tl.float32)

                valid = (cols < N_K)
                if IS_CAUSAL:
                    valid = valid & (cols <= q_pos)
                if HAS_DOC_IDS:
                    b_idx = (bh // H_Q).to(tl.int64)
                    doc_base = doc_ids_ptr + b_idx * stride_db
                    doc_q = tl.load(doc_base + q_pos)
                    doc_k = tl.load(doc_base + cols, mask=mask_c, other=0)
                    valid = valid & (doc_q == doc_k) & (doc_q > 0)
                if IS_CAUSAL or HAS_DOC_IDS or (not EVEN_N):
                    s = tl.where(valid, s, -float("inf"))

                finite = valid & (s > -float("inf")) & (s < float("inf"))
                delta = tl.where(finite, tl.where(s == m_val, 0.0, m_val - s), float("inf"))
                u = delta * ra_scale
                active = finite & (u < 1.0)
                safe_u = tl.where(active, u, 0.0)
                inv_1pu = 1.0 / (1.0 + safe_u)
                q_r = tl.where(active, (1.0 - safe_u) * inv_1pu, 0.0)
                q2 = q_r * q_r
                q4 = q2 * q2
                q7 = q_r * q2 * q4
                inv_l = 1.0 / l_val
                p = tl.where(active, (q4 * q4) * inv_l, 0.0)
                # Fuse sm_scale into ds so downstream dQ = dS @ K and dK = dS^T @ Q skip scaling passes.
                pw = (16.0 * ra_scale * sm_scale * inv_l) * q7 * (inv_1pu * inv_1pu)
                ds_direct = tl.where(active, pw * (dp - d_val), 0.0)
                sum_ds = tl.sum(ds_direct, axis=0)
                ds = ds_direct - tl.where(cols == m_idx, sum_ds, 0.0)
                if EVEN_N:
                    tl.store(scores_ptr + off + cols, p)
                    tl.store(dp_ptr + off + cols, ds)
                else:
                    tl.store(scores_ptr + off + cols, p, mask=mask_c)
                    tl.store(dp_ptr + off + cols, ds, mask=mask_c)
else:
    _ra_hybrid_scores_fwd_kernel = None
    _ra_hybrid_scores_bwd_kernel = None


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
    if has_decay or return_block_mask or N_K <= 0 or N_K > _HYBRID_MAX_NK:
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


def _hybrid_launch_params(k_end: int) -> Tuple[int, bool, int, int]:
    bn = max(16, triton.next_power_of_2(k_end))
    even_n = k_end == bn
    if bn <= 1024:
        return bn, even_n, 1, 4
    if bn <= 2048:
        return bn, even_n, 2, 1
    return bn, even_n, 4, 1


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
    """Chunked cuBLAS + fused Triton score forward pass (GQA without K/V expansion, causal upper-triangle skip)."""
    B, H, N_Q, D = q.shape
    H_KV, N_K = k.shape[1], k.shape[2]
    group = H // H_KV
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()

    has_doc = doc_ids is not None
    if has_doc:
        doc_c = doc_ids if (doc_ids.dtype == torch.int32 and doc_ids.is_contiguous()) else doc_ids.to(torch.int32).contiguous()
        stride_db = doc_c.stride(0)
    else:
        doc_c = q_c
        stride_db = 0

    out = torch.empty_like(q_c)
    m_all = torch.empty((B, H, N_Q), device=q_c.device, dtype=torch.float32)
    l_all = torch.empty((B, H, N_Q), device=q_c.device, dtype=torch.float32)
    idx_all = torch.empty((B, H, N_Q), device=q_c.device, dtype=torch.int32)

    # View Q/O as (B*H_KV, group, N_Q, D) and K/V as (B*H_KV, N_K, D) for GQA cuBLAS bmm without K/V expansion.
    bh_kv = B * H_KV
    q4 = q_c.view(bh_kv, group, N_Q, D)
    o4 = out.view(bh_kv, group, N_Q, D)
    k3 = k_c.view(bh_kv, N_K, D)
    v3 = v_c.view(bh_kv, N_K, D)
    q_chunk = _HYBRID_Q_CHUNK

    for qs in range(0, N_Q, q_chunk):
        qe = min(N_Q, qs + q_chunk)
        q_len = qe - qs
        k_end = min(N_K, qe) if is_causal else N_K
        if k_end <= 0:
            o4[:, :, qs:qe, :].zero_()
            m_all[:, :, qs:qe].fill_(-float("inf"))
            l_all[:, :, qs:qe].fill_(1.0)
            idx_all[:, :, qs:qe].fill_(N_K)
            continue

        q_sl = q4[:, :, qs:qe, :].contiguous().view(bh_kv, group * q_len, D) if group > 1 else q4[:, 0, qs:qe, :]
        scores = torch.bmm(q_sl, k3[:, :k_end, :].transpose(1, 2))
        bn, even_n, nw, rpcta = _hybrid_launch_params(k_end)
        n_rows = B * H * q_len
        _ra_hybrid_scores_fwd_kernel[(triton.cdiv(n_rows, rpcta),)](
            scores, m_all, l_all, idx_all, doc_c, stride_db,
            n_rows, H, q_len, N_Q, k_end, qs,
            sm_scale=float(sm_scale), ra_scale=float(ra_scale),
            IS_CAUSAL=bool(is_causal), HAS_DOC_IDS=has_doc,
            EVEN_N=even_n, BLOCK_N=bn, ROWS_PER_CTA=rpcta,
            num_warps=nw, enable_fp_fusion=True,
        )
        if group == 1:
            torch.bmm(scores, v3[:, :k_end, :], out=o4[:, 0, qs:qe, :])
        else:
            o_sl = torch.bmm(scores, v3[:, :k_end, :])
            o4[:, :, qs:qe, :].copy_(o_sl.view(bh_kv, group, q_len, D))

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
    """Chunked cuBLAS + fused Triton score backward pass with in-place baddbmm_ accumulation."""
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
        doc_c = doc_ids if (doc_ids.dtype == torch.int32 and doc_ids.is_contiguous()) else doc_ids.to(torch.int32).contiguous()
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
    dk = torch.zeros_like(k_c)
    dv = torch.zeros_like(v_c)

    bh_kv = B * H_KV
    q4 = q_c.view(bh_kv, group, N_Q, D)
    do4 = do_c.view(bh_kv, group, N_Q, D)
    dq4 = dq.view(bh_kv, group, N_Q, D)
    k3 = k_c.view(bh_kv, N_K, D)
    v3 = v_c.view(bh_kv, N_K, D)
    dk3 = dk.view(bh_kv, N_K, D)
    dv3 = dv.view(bh_kv, N_K, D)
    q_chunk = _HYBRID_Q_CHUNK

    for qs in range(0, N_Q, q_chunk):
        qe = min(N_Q, qs + q_chunk)
        q_len = qe - qs
        k_end = min(N_K, qe) if is_causal else N_K
        if k_end <= 0:
            dq4[:, :, qs:qe, :].zero_()
            continue

        q_sl = q4[:, :, qs:qe, :].contiguous().view(bh_kv, group * q_len, D) if group > 1 else q4[:, 0, qs:qe, :]
        do_sl = do4[:, :, qs:qe, :].contiguous().view(bh_kv, group * q_len, D) if group > 1 else do4[:, 0, qs:qe, :]
        k_sl = k3[:, :k_end, :]
        v_sl = v3[:, :k_end, :]

        scores = torch.bmm(q_sl, k_sl.transpose(1, 2))
        dp = torch.bmm(do_sl, v_sl.transpose(1, 2))
        bn, even_n, nw, rpcta = _hybrid_launch_params(k_end)
        n_rows = B * H * q_len
        _ra_hybrid_scores_bwd_kernel[(triton.cdiv(n_rows, rpcta),)](
            scores, dp, m_c, l_c, idx_c, d_all, doc_c, stride_db,
            n_rows, H, q_len, N_Q, k_end, qs,
            sm_scale=float(sm_scale), ra_scale=float(ra_scale),
            IS_CAUSAL=bool(is_causal), HAS_DOC_IDS=has_doc,
            EVEN_N=even_n, BLOCK_N=bn, ROWS_PER_CTA=rpcta,
            num_warps=nw, enable_fp_fusion=True,
        )
        if group == 1:
            torch.bmm(dp, k_sl, out=dq4[:, 0, qs:qe, :])
        else:
            dq_sl = torch.bmm(dp, k_sl)
            dq4[:, :, qs:qe, :].copy_(dq_sl.view(bh_kv, group, q_len, D))
        dv3[:, :k_end, :].baddbmm_(scores.transpose(1, 2), do_sl)
        dk3[:, :k_end, :].baddbmm_(dp.transpose(1, 2), q_sl)

    return dq, dk, dv


__all__ = [
    "should_use_hybrid_ra_attention",
    "triton_hybrid_ra_attention_bwd",
    "triton_hybrid_ra_attention_fwd",
]
