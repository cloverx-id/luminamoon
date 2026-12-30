"""Fused Triton score kernels for 1D and 2D-tiled SM-aware cuBLAS hybrid Flash-RaAttention."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Tuple

from ._base import HAS_TRITON, tl, triton


def _hybrid_launch_params(k_len: int) -> Tuple[int, bool, int, int]:
    """Select `(BLOCK_N, EVEN_N, num_warps, ROWS_PER_CTA)` tuned to avoid register spills on sm_75."""
    bn = max(16, triton.next_power_of_2(k_len))
    even_n = k_len == bn
    if bn <= 1024:
        return bn, even_n, 1, 4
    if bn <= 2048:
        return bn, even_n, 2, 1
    return bn, even_n, 4, 1


if TYPE_CHECKING:
    _ra_hybrid_scores_fwd_kernel: Any = None
    _ra_hybrid_scores_bwd_kernel: Any = None
    _ra_hybrid_scores_max_tile_kernel: Any = None
    _ra_hybrid_scores_phi_tile_kernel: Any = None
    _ra_hybrid_scores_bwd_tile_kernel: Any = None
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
        K_LEN,
        N_K_TOT,
        q_start,
        k_start,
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
        mask_c = cols < K_LEN
        k_pos = k_start + cols
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row = row_base + r
            if row < n_rows:
                off = row.to(tl.int64) * K_LEN
                bh = row // Q_LEN
                q_local = row - bh * Q_LEN
                q_pos = q_start + q_local
                stat_idx = bh.to(tl.int64) * N_Q_TOT + q_pos

                s = (
                    tl.load(scores_ptr + off + cols).to(tl.float32)
                    if EVEN_N
                    else tl.load(scores_ptr + off + cols, mask=mask_c, other=-float("inf")).to(tl.float32)
                ) * sm_scale

                valid = cols < K_LEN
                if IS_CAUSAL:
                    valid = valid & (k_pos <= q_pos)
                if HAS_DOC_IDS:
                    b_idx = (bh // H_Q).to(tl.int64)
                    doc_base = doc_ids_ptr + b_idx * stride_db
                    doc_q = tl.load(doc_base + q_pos)
                    doc_k = tl.load(doc_base + k_pos, mask=mask_c, other=0)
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
                tl.store(
                    m_idx_ptr + stat_idx,
                    tl.where(max_s > -float("inf"), k_start + max_idx.to(tl.int32), N_K_TOT),
                )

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
        K_LEN,
        q_start,
        k_start,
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
        mask_c = cols < K_LEN
        k_pos = k_start + cols
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row = row_base + r
            if row < n_rows:
                off = row.to(tl.int64) * K_LEN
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

                valid = cols < K_LEN
                if IS_CAUSAL:
                    valid = valid & (k_pos <= q_pos)
                if HAS_DOC_IDS:
                    b_idx = (bh // H_Q).to(tl.int64)
                    doc_base = doc_ids_ptr + b_idx * stride_db
                    doc_q = tl.load(doc_base + q_pos)
                    doc_k = tl.load(doc_base + k_pos, mask=mask_c, other=0)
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
                ds = ds_direct - tl.where(k_pos == m_idx, sum_ds, 0.0)
                if EVEN_N:
                    tl.store(scores_ptr + off + cols, p)
                    tl.store(dp_ptr + off + cols, ds)
                else:
                    tl.store(scores_ptr + off + cols, p, mask=mask_c)
                    tl.store(dp_ptr + off + cols, ds, mask=mask_c)

    @triton.jit
    def _ra_hybrid_scores_max_tile_kernel(
        scores_ptr,
        m_chunk_ptr,
        idx_chunk_ptr,
        doc_ids_ptr,
        stride_db,
        n_rows,
        H_Q,
        Q_LEN,
        K_LEN,
        q_start,
        k_start,
        sm_scale: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        """Pass 1 of 2D-tiled forward: update running row max and leftmost max_idx across K-tiles."""
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask_c = cols < K_LEN
        k_pos = k_start + cols
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row = row_base + r
            if row < n_rows:
                off = row.to(tl.int64) * K_LEN
                bh = row // Q_LEN
                q_local = row - bh * Q_LEN
                q_pos = q_start + q_local

                s = (
                    tl.load(scores_ptr + off + cols).to(tl.float32)
                    if EVEN_N
                    else tl.load(scores_ptr + off + cols, mask=mask_c, other=-float("inf")).to(tl.float32)
                ) * sm_scale

                valid = cols < K_LEN
                if IS_CAUSAL:
                    valid = valid & (k_pos <= q_pos)
                if HAS_DOC_IDS:
                    b_idx = (bh // H_Q).to(tl.int64)
                    doc_base = doc_ids_ptr + b_idx * stride_db
                    doc_q = tl.load(doc_base + q_pos)
                    doc_k = tl.load(doc_base + k_pos, mask=mask_c, other=0)
                    valid = valid & (doc_q == doc_k) & (doc_q > 0)
                if IS_CAUSAL or HAS_DOC_IDS or (not EVEN_N):
                    s = tl.where(valid, s, -float("inf"))

                s_safe = tl.where(s == s, s, -float("inf"))
                tile_m, tile_arg = tl.max(
                    s_safe, axis=0, return_indices=True, return_indices_tie_break_left=True
                )
                tile_idx = k_start + tile_arg.to(tl.int32)
                cur_m = tl.load(m_chunk_ptr + row)
                cur_idx = tl.load(idx_chunk_ptr + row)
                better = (tile_m > cur_m) | (
                    (tile_m == cur_m) & (tile_m > -float("inf")) & (tile_idx < cur_idx)
                )
                tl.store(m_chunk_ptr + row, tl.where(better, tile_m, cur_m))
                tl.store(idx_chunk_ptr + row, tl.where(better, tile_idx, cur_idx))

    @triton.jit
    def _ra_hybrid_scores_phi_tile_kernel(
        scores_ptr,
        m_chunk_ptr,
        l_chunk_ptr,
        tile_l_chunk_ptr,
        doc_ids_ptr,
        stride_db,
        n_rows,
        H_Q,
        Q_LEN,
        K_LEN,
        q_start,
        k_start,
        sm_scale: tl.constexpr,
        ra_scale: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        """Pass 2 of 2D-tiled forward: emit tile-normalized weights in-place and record tile/global l."""
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask_c = cols < K_LEN
        k_pos = k_start + cols
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row = row_base + r
            if row < n_rows:
                off = row.to(tl.int64) * K_LEN
                bh = row // Q_LEN
                q_local = row - bh * Q_LEN
                q_pos = q_start + q_local

                s = (
                    tl.load(scores_ptr + off + cols).to(tl.float32)
                    if EVEN_N
                    else tl.load(scores_ptr + off + cols, mask=mask_c, other=-float("inf")).to(tl.float32)
                ) * sm_scale

                valid = cols < K_LEN
                if IS_CAUSAL:
                    valid = valid & (k_pos <= q_pos)
                if HAS_DOC_IDS:
                    b_idx = (bh // H_Q).to(tl.int64)
                    doc_base = doc_ids_ptr + b_idx * stride_db
                    doc_q = tl.load(doc_base + q_pos)
                    doc_k = tl.load(doc_base + k_pos, mask=mask_c, other=0)
                    valid = valid & (doc_q == doc_k) & (doc_q > 0)
                if IS_CAUSAL or HAS_DOC_IDS or (not EVEN_N):
                    s = tl.where(valid, s, -float("inf"))

                m_val = tl.load(m_chunk_ptr + row)
                finite = valid & (s > -float("inf")) & (s < float("inf"))
                delta = tl.where(finite, tl.where(s == m_val, 0.0, m_val - s), float("inf"))
                u = delta * ra_scale
                q_r = tl.where(finite, tl.maximum(1.0 - u, 0.0) / (1.0 + u), 0.0)
                q2 = q_r * q_r
                q4 = q2 * q2
                phi = tl.where(finite, q4 * q4, 0.0)
                tile_l = tl.sum(phi, axis=0)
                cur_l = tl.load(l_chunk_ptr + row)
                tl.store(l_chunk_ptr + row, cur_l + tile_l)
                tl.store(tile_l_chunk_ptr + row, tile_l)
                p_tile = phi / tl.where(tile_l > 0.0, tile_l, 1.0)
                if EVEN_N:
                    tl.store(scores_ptr + off + cols, p_tile)
                else:
                    tl.store(scores_ptr + off + cols, p_tile, mask=mask_c)

    @triton.jit
    def _ra_hybrid_scores_bwd_tile_kernel(
        scores_ptr,
        dp_ptr,
        m_ptr,
        l_ptr,
        d_ptr,
        c_chunk_ptr,
        doc_ids_ptr,
        stride_db,
        n_rows,
        H_Q,
        Q_LEN,
        N_Q_TOT,
        K_LEN,
        q_start,
        k_start,
        sm_scale: tl.constexpr,
        ra_scale: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        """Single-pass 2D-tiled backward: emit P and ds_direct, accumulating global row sum into c_chunk."""
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask_c = cols < K_LEN
        k_pos = k_start + cols
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row = row_base + r
            if row < n_rows:
                off = row.to(tl.int64) * K_LEN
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
                d_val = tl.load(d_ptr + stat_idx).to(tl.float32)

                valid = cols < K_LEN
                if IS_CAUSAL:
                    valid = valid & (k_pos <= q_pos)
                if HAS_DOC_IDS:
                    b_idx = (bh // H_Q).to(tl.int64)
                    doc_base = doc_ids_ptr + b_idx * stride_db
                    doc_q = tl.load(doc_base + q_pos)
                    doc_k = tl.load(doc_base + k_pos, mask=mask_c, other=0)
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
                pw = (16.0 * ra_scale * sm_scale * inv_l) * q7 * (inv_1pu * inv_1pu)
                ds_direct = tl.where(active, pw * (dp - d_val), 0.0)
                cur_c = tl.load(c_chunk_ptr + row)
                tl.store(c_chunk_ptr + row, cur_c + tl.sum(ds_direct, axis=0))
                if EVEN_N:
                    tl.store(scores_ptr + off + cols, p)
                    tl.store(dp_ptr + off + cols, ds_direct)
                else:
                    tl.store(scores_ptr + off + cols, p, mask=mask_c)
                    tl.store(dp_ptr + off + cols, ds_direct, mask=mask_c)
else:
    _ra_hybrid_scores_fwd_kernel = None
    _ra_hybrid_scores_bwd_kernel = None
    _ra_hybrid_scores_max_tile_kernel = None
    _ra_hybrid_scores_phi_tile_kernel = None
    _ra_hybrid_scores_bwd_tile_kernel = None


__all__ = [
    "_hybrid_launch_params",
    "_ra_hybrid_scores_bwd_kernel",
    "_ra_hybrid_scores_bwd_tile_kernel",
    "_ra_hybrid_scores_fwd_kernel",
    "_ra_hybrid_scores_max_tile_kernel",
    "_ra_hybrid_scores_phi_tile_kernel",
]
