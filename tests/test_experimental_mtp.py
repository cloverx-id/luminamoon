"""Tests for `luminamoon.experimental.nn.MultiTokenPrediction` (MTP) on top of `LinearCrossEntropy`."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from luminamoon.experimental.nn import MTPDepthBlock, MTPOutput, MultiTokenPrediction
from luminamoon.optimizer import LuminaV


def _reference_mtp_loss(
    mtp: MultiTokenPrediction,
    h: torch.Tensor,
    targets: torch.Tensor,
    w_lm: torch.Tensor,
    emb: nn.Embedding,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    B, S, D = h.shape
    V = w_lm.shape[0]
    active_depth = min(mtp.depth, max(0, S - 1))

    logits0 = F.linear(h, w_lm, bias) * mtp.logit_scale
    main_loss = F.cross_entropy(
        logits0.reshape(-1, V),
        targets.reshape(-1),
        ignore_index=mtp.ignore_index,
        label_smoothing=mtp.label_smoothing,
    )
    mtp_losses: list[torch.Tensor] = []
    h_prev = h
    chain_valid: torch.Tensor | None = None
    for k in range(1, active_depth + 1):
        s_k = S - k
        h_in = h_prev[:, :s_k, :] if mtp.mode == "sequential" else h[:, :s_k, :]
        t_k = targets[:, k : k + s_k]
        tok_emb = None
        if mtp.mode == "sequential":
            cond_ids = targets[:, k - 1 : k - 1 + s_k]
            cond_valid = (cond_ids != mtp.ignore_index) & (cond_ids >= 0) & (cond_ids < V)
            chain_valid = cond_valid if chain_valid is None else (chain_valid[:, :-1] & cond_valid)
            tok_emb = emb(cond_ids.clamp(0, V - 1)) * chain_valid.unsqueeze(-1).to(h.dtype)
            t_k = torch.where(chain_valid, t_k, mtp.ignore_index)
        h_k = mtp.blocks[k - 1](h_in, tok_emb)
        logits_k = F.linear(h_k, w_lm, bias) * mtp.logit_scale
        l_k = F.cross_entropy(
            logits_k.reshape(-1, V),
            t_k.reshape(-1),
            ignore_index=mtp.ignore_index,
            label_smoothing=mtp.label_smoothing,
        )
        mtp_losses.append(l_k)
        h_prev = h_k

    total = mtp.main_weight * main_loss
    if active_depth > 0 and mtp.mtp_weight > 0.0:
        for l_k in mtp_losses:
            total = total + (mtp.mtp_weight / active_depth) * l_k
    return total, main_loss, mtp_losses


@pytest.mark.parametrize("mode", ["sequential", "parallel"])
@pytest.mark.parametrize("batched_lce", [True, False])
def test_mtp_parity_forward_and_backward(mode: str, batched_lce: bool) -> None:
    torch.manual_seed(42)
    B, S, D, V = 3, 12, 32, 64
    h = torch.randn(B, S, D, requires_grad=True)
    w_lm = torch.randn(V, D, requires_grad=True)
    bias = torch.randn(V, requires_grad=True)
    emb = nn.Embedding(V, D)
    targets = torch.randint(0, V, (B, S))
    targets[0, -2:] = -100

    mtp = MultiTokenPrediction(
        D, depth=3, mode=mode, mtp_weight=0.3, label_smoothing=0.05, batched_lce=batched_lce  # type: ignore[arg-type]
    )
    out = mtp(h, targets, w_lm, embed_tokens=emb if mode == "sequential" else None, lm_head_bias=bias)
    assert isinstance(out, MTPOutput)
    assert len(out.mtp_losses) == 3
    assert len(out.mtp_hidden_states) == 3
    out.total_loss.backward()

    h_grad = h.grad.clone()  # type: ignore[union-attr]
    w_grad = w_lm.grad.clone()  # type: ignore[union-attr]
    b_grad = bias.grad.clone()  # type: ignore[union-attr]
    e_grad = emb.weight.grad.clone() if emb.weight.grad is not None else None

    h2 = h.detach().clone().requires_grad_(True)
    w2 = w_lm.detach().clone().requires_grad_(True)
    b2 = bias.detach().clone().requires_grad_(True)
    emb2 = nn.Embedding(V, D)
    emb2.load_state_dict(emb.state_dict())
    mtp2 = MultiTokenPrediction(
        D, depth=3, mode=mode, mtp_weight=0.3, label_smoothing=0.05, batched_lce=batched_lce  # type: ignore[arg-type]
    )
    mtp2.load_state_dict(mtp.state_dict())

    ref_total, ref_main, ref_mtps = _reference_mtp_loss(mtp2, h2, targets, w2, emb2, b2)
    ref_total.backward()

    assert torch.allclose(out.total_loss, ref_total, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out.main_loss, ref_main, atol=1e-5, rtol=1e-5)
    for l_got, l_ref in zip(out.mtp_losses, ref_mtps, strict=True):
        assert torch.allclose(l_got, l_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_grad, h2.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
    assert torch.allclose(w_grad, w2.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
    assert torch.allclose(b_grad, b2.grad, atol=1e-5, rtol=1e-5)  # type: ignore[arg-type]
    if mode == "sequential":
        assert e_grad is not None and emb2.weight.grad is not None
        assert torch.allclose(e_grad, emb2.weight.grad, atol=1e-5, rtol=1e-5)


def test_mtp_causal_no_future_leakage() -> None:
    torch.manual_seed(0)
    B, S, D, V = 2, 10, 24, 32
    h = torch.randn(B, S, D)
    w_lm = torch.randn(V, D)
    emb = nn.Embedding(V, D)
    t1 = torch.randint(0, V, (B, S))
    t2 = t1.clone()
    t2[:, 6:] = (t2[:, 6:] + 1) % V

    mtp = MultiTokenPrediction(D, depth=2, mode="sequential")
    o1 = mtp(h, t1, w_lm, embed_tokens=emb)
    o2 = mtp(h, t2, w_lm, embed_tokens=emb)
    # Depth 1 at t < 6 conditions on targets[:, t], so positions 0..5 must be identical.
    assert torch.allclose(o1.mtp_hidden_states[0][:, :6], o2.mtp_hidden_states[0][:, :6], atol=0.0)
    # Depth 2 at t < 5 conditions on targets[:, t+1], so positions 0..4 must be identical.
    assert torch.allclose(o1.mtp_hidden_states[1][:, :5], o2.mtp_hidden_states[1][:, :5], atol=0.0)


def test_mtp_edge_cases_short_seq_and_all_masked() -> None:
    torch.manual_seed(1)
    B, D, V = 2, 16, 32
    w_lm = torch.randn(V, D, requires_grad=True)
    emb = nn.Embedding(V, D)
    mtp = MultiTokenPrediction(D, depth=4, mode="sequential")

    # Sequence shorter than depth: S = 2 -> active_depth = 1.
    h_short = torch.randn(B, 2, D, requires_grad=True)
    t_short = torch.randint(0, V, (B, 2))
    out_s = mtp(h_short, t_short, w_lm, embed_tokens=emb)
    assert len(out_s.mtp_losses) == 1
    out_s.total_loss.backward()
    assert torch.isfinite(h_short.grad).all()  # type: ignore[arg-type]

    # All-masked targets: must return finite zero loss and zero grad without NaN.
    h_mask = torch.randn(B, 6, D, requires_grad=True)
    t_mask = torch.full((B, 6), -100, dtype=torch.long)
    out_m = mtp(h_mask, t_mask, w_lm, embed_tokens=emb)
    assert out_m.total_loss.item() == 0.0
    out_m.total_loss.backward()
    assert torch.isfinite(h_mask.grad).all()  # type: ignore[arg-type]


def test_mtp_draft_step_and_luminav_training() -> None:
    torch.manual_seed(9)
    B, S, D, V = 2, 16, 32, 48
    emb = nn.Embedding(V, D)
    lm_head = nn.Linear(D, V, bias=False)
    mtp = MultiTokenPrediction(D, depth=2, mode="sequential")

    opt = LuminaV(
        list(emb.parameters()) + list(lm_head.parameters()) + list(mtp.parameters()),
        lr=1e-2,
    )
    tokens = torch.randint(0, V, (B, S + 1))
    x_ids, y_ids = tokens[:, :-1], tokens[:, 1:]

    losses: list[float] = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        h = emb(x_ids)
        out = mtp(h, y_ids, lm_head.weight, embed_tokens=emb)
        out.total_loss.backward()
        opt.step()
        losses.append(float(out.total_loss.item()))

    assert all(torch.isfinite(torch.tensor(v)) for v in losses)
    assert losses[-1] < losses[0]

    # Speculative draft step
    drafts, draft_h = mtp.draft_step(
        emb(x_ids)[:, -1, :], y_ids[:, -1], lm_head.weight, embed_tokens=emb
    )
    assert drafts.shape == (B, 2)
    assert len(draft_h) == 2 and draft_h[0].shape == (B, D)


def test_mtp_packed_doc_boundary_blocks_cross_doc_and_emb0_grad() -> None:
    torch.manual_seed(5)
    B, S, D, V = 1, 8, 16, 32
    h = torch.randn(B, S, D, requires_grad=True)
    w_lm = torch.randn(V, D, requires_grad=True)
    emb = nn.Embedding(V, D)
    # Use token IDs >= 1 only, with -100 at position 3 separating two packed documents.
    targets = torch.tensor([[2, 3, 4, -100, 5, 6, 7, 8]], dtype=torch.long)

    mtp = MultiTokenPrediction(D, depth=2, mode="sequential")
    out = mtp(h, targets, w_lm, embed_tokens=emb)
    out.total_loss.backward()
    assert emb.weight.grad is not None
    # Row 0 must receive zero gradient despite -100 in targets.
    assert emb.weight.grad[0].abs().max().item() == 0.0


def test_mtp_validation_errors() -> None:
    with pytest.raises(ValueError, match="depth"):
        MultiTokenPrediction(16, depth=0)
    with pytest.raises(ValueError, match="mode"):
        MTPDepthBlock(16, mode="invalid")  # type: ignore[arg-type]
    mtp = MultiTokenPrediction(16, depth=1, mode="sequential")
    with pytest.raises(ValueError, match="embed_tokens"):
        mtp(torch.randn(2, 4, 16), torch.zeros(2, 4, dtype=torch.long), torch.randn(32, 16))
    with pytest.raises(ValueError, match="batch size"):
        mtp.draft_step(
            torch.randn(2, 16),
            torch.zeros(1, dtype=torch.long),
            torch.randn(32, 16),
            embed_tokens=nn.Embedding(32, 16),
        )
