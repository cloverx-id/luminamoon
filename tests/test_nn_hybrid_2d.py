"""Tests for 2D-tiled SM-aware cuBLAS + Triton hybrid Flash-RaAttention and doc_ids tile skipping."""

from __future__ import annotations

import math

import pytest
import torch

from luminamoon.nn.attention import ra_attention
from luminamoon.nn.kernels import _attn_hybrid as hybrid_mod
from luminamoon.nn.kernels._base import HAS_TRITON


def test_should_use_hybrid_supports_long_context_on_pre_ampere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hybrid_mod, "HAS_TRITON", True)
    monkeypatch.setattr(hybrid_mod, "_ra_hybrid_scores_fwd_kernel", object())
    monkeypatch.setattr(hybrid_mod, "_USE_HYBRID_CACHE", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (7, 5))

    for nk in (512, 4096, 8192, 16384, 32768):
        assert hybrid_mod.should_use_hybrid_ra_attention(
            torch.device("cuda:0"), nk, has_decay=False, return_block_mask=False
        )
    assert not hybrid_mod.should_use_hybrid_ra_attention(
        torch.device("cuda:0"), 0, has_decay=False, return_block_mask=False
    )
    assert not hybrid_mod.should_use_hybrid_ra_attention(
        torch.device("cuda:0"), 16384, has_decay=True, return_block_mask=False
    )
    assert not hybrid_mod.should_use_hybrid_ra_attention(
        torch.device("cuda:0"), 16384, has_decay=False, return_block_mask=True
    )

    monkeypatch.setattr(hybrid_mod, "_USE_HYBRID_CACHE", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (8, 0))
    assert not hybrid_mod.should_use_hybrid_ra_attention(
        torch.device("cuda:0"), 16384, has_decay=False, return_block_mask=False
    )


def test_doc_chunk_bounds_and_active_tile_skipping_16k() -> None:
    # 16,384 packed tokens containing 311 documents (51 tokens/doc) plus trailing padding
    seq_len = 16_384
    doc_ids = torch.zeros((1, seq_len), dtype=torch.int32)
    doc_id = 1
    pos = 0
    while pos + 51 <= seq_len - 512:
        doc_ids[0, pos : pos + 51] = doc_id
        doc_id += 1
        pos += 51

    q_chunk = 256
    k_chunk = 1024
    q_mins, q_maxs = hybrid_mod._compute_doc_chunk_bounds(doc_ids, q_chunk)
    k_mins, k_maxs = hybrid_mod._compute_doc_chunk_bounds(doc_ids, k_chunk)

    total_causal_tiles = 0
    kept_tiles = 0
    single_pass_q_chunks = 0
    for qi, qs in enumerate(range(0, seq_len, q_chunk)):
        qe = min(seq_len, qs + q_chunk)
        total_causal_tiles += (qe + k_chunk - 1) // k_chunk
        tiles, use_1d, k_lo, k_hi = hybrid_mod._resolve_active_k_tiles(
            qi, qe, seq_len,
            is_causal=True, has_doc=True, k_chunk=k_chunk,
            q_mins=q_mins, q_maxs=q_maxs, k_mins=k_mins, k_maxs=k_maxs,
        )
        kept_tiles += len(tiles)
        if tiles:
            assert use_1d
            assert k_hi - k_lo <= 2 * k_chunk
            single_pass_q_chunks += 1

    # Packed 16K skips >80% of causal K-tiles and routes every active Q-chunk to 1D single-pass
    assert kept_tiles < 0.2 * total_causal_tiles
    assert single_pass_q_chunks == (seq_len - 512) // q_chunk
    # Last two Q-chunks are pure padding (doc_id == 0) and must yield zero tiles
    last_tiles, _, _, _ = hybrid_mod._resolve_active_k_tiles(
        len(q_mins) - 1, seq_len, seq_len,
        is_causal=True, has_doc=True, k_chunk=k_chunk,
        q_mins=q_mins, q_maxs=q_maxs, k_mins=k_mins, k_maxs=k_maxs,
    )
    assert last_tiles == []


def test_resolve_active_k_tiles_switches_to_2d_above_4096() -> None:
    tiles, use_1d, k_lo, k_hi = hybrid_mod._resolve_active_k_tiles(
        0, 16_384, 16_384,
        is_causal=True, has_doc=False, k_chunk=2048,
        q_mins=[], q_maxs=[], k_mins=[], k_maxs=[],
    )
    assert not use_1d
    assert (k_lo, k_hi) == (0, 16_384)
    assert len(tiles) == 8
    assert tiles[0] == (0, 2048) and tiles[-1] == (14_336, 16_384)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Requires CUDA + Triton for live GPU hybrid 2D-tiled parity check",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("has_doc", [False, True])
def test_cuda_hybrid_2d_tiled_fwd_bwd_parity(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    has_doc: bool,
) -> None:
    """Force 2D-tiled path at small K-chunk on GPU and verify fwd/bwd numerical parity vs CPU reference."""
    torch.manual_seed(31)
    monkeypatch.setattr(hybrid_mod, "_HYBRID_1D_MAX_NK", 128)
    monkeypatch.setattr(hybrid_mod, "_HYBRID_Q_CHUNK", 64)
    monkeypatch.setattr(hybrid_mod, "_HYBRID_K_CHUNK", 96)
    monkeypatch.setattr(hybrid_mod, "_HYBRID_DOC_K_CHUNK", 96)

    B, H, H_KV, N, D = 2, 8, 2, 320, 64
    q = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
    k = torch.randn(B, H_KV, N, D, device="cuda", dtype=dtype)
    v = torch.randn(B, H_KV, N, D, device="cuda", dtype=dtype)
    go = torch.randn_like(q)

    doc_ids = None
    if has_doc:
        # Include a long doc > _HYBRID_1D_MAX_NK (200 tok) + short doc (60 tok) + padding (60 tok)
        doc_ids = torch.cat([
            torch.full((B, 200), 1, dtype=torch.int32, device="cuda"),
            torch.full((B, 60), 2, dtype=torch.int32, device="cuda"),
            torch.zeros((B, 60), dtype=torch.int32, device="cuda"),
        ], dim=1)

    sm_scale = 1.0 / math.sqrt(D)
    out, m, l, m_idx = hybrid_mod.triton_hybrid_ra_attention_fwd(
        q, k, v, is_causal=True, sm_scale=sm_scale, ra_scale=0.0625, doc_ids=doc_ids
    )
    dq, dk, dv = hybrid_mod.triton_hybrid_ra_attention_bwd(
        go, q, k, v, out, m, l, m_idx,
        is_causal=True, sm_scale=sm_scale, ra_scale=0.0625, doc_ids=doc_ids,
    )

    qc = q.detach().float().cpu().requires_grad_(True)
    kc = k.detach().float().cpu().requires_grad_(True)
    vc = v.detach().float().cpu().requires_grad_(True)
    yc = ra_attention(
        qc, kc, vc, is_causal=True, doc_ids=doc_ids.cpu() if doc_ids is not None else None
    )
    yc.backward(go.detach().float().cpu())

    atol = 2e-4 if dtype == torch.float32 else 2e-2
    rtol = 2e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out.float().cpu(), yc.detach(), atol=atol, rtol=rtol)
    torch.testing.assert_close(dq.float().cpu(), qc.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(dk.float().cpu(), kc.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(dv.float().cpu(), vc.grad, atol=atol, rtol=rtol)


def test_resolve_active_k_tiles_negative_doc_ids_short_circuit() -> None:
    tiles, use_1d, k_lo, k_hi = hybrid_mod._resolve_active_k_tiles(
        qi=0,
        qe=64,
        N_K=128,
        k_chunk=64,
        is_causal=False,
        has_doc=True,
        q_mins=[-5, 1],
        q_maxs=[-1, 2],
        k_mins=[-5, 1],
        k_maxs=[-1, 2],
    )
    assert tiles == []
    assert use_1d is False
    assert (k_lo, k_hi) == (0, 0)

    tiles_q1, _, _, _ = hybrid_mod._resolve_active_k_tiles(
        qi=1,
        qe=128,
        N_K=128,
        k_chunk=64,
        is_causal=False,
        has_doc=True,
        q_mins=[-5, 1],
        q_maxs=[-1, 2],
        k_mins=[-5, 1],
        k_maxs=[-1, 2],
    )
    assert tiles_q1 == [(64, 128)]


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="requires CUDA + Triton")
def test_hybrid_2d_fp16_large_value_no_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hybrid_mod, "_HYBRID_1D_MAX_NK", 512)
    monkeypatch.setattr(hybrid_mod, "_HYBRID_K_CHUNK", 2048)

    q = torch.zeros((1, 2, 16, 32), device="cuda", dtype=torch.float16)
    k = torch.zeros((1, 2, 2048, 32), device="cuda", dtype=torch.float16)
    v = torch.full((1, 2, 2048, 32), 40.0, device="cuda", dtype=torch.float16)
    out, _, _, _ = hybrid_mod.triton_hybrid_ra_attention_fwd(
        q, k, v, is_causal=False, sm_scale=1.0 / (32.0 ** 0.5), ra_scale=0.0625, doc_ids=None
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float().cpu(), torch.full((1, 2, 16, 32), 40.0), atol=1e-1, rtol=1e-2)
