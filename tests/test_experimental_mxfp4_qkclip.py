"""Tests for Full MXFP4 recipe (RHT + 2D-block + 3D Weyl-Kronecker SR) and QK-Clip."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from luminamoon.experimental.nn import (
    MXFP4Linear,
    QKClipController,
    compute_max_attention_logits,
    qk_clip_weights,
    quantize_mxfp4,
    random_hadamard_transform,
)
from luminamoon.optimizer import LuminaV


def test_rht_orthogonality_and_outlier_suppression() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 16, 64)
    w = torch.randn(32, 64)
    xr = random_hadamard_transform(x, block_size=16, seed=42)
    wr = random_hadamard_transform(w, block_size=16, seed=42)
    # R^T R = I preserves inner products.
    assert torch.allclose(xr @ wr.T, x @ w.T, atol=1e-4, rtol=1e-4)
    # Roundtrip inverse recovers original tensor.
    x_rec = random_hadamard_transform(xr, block_size=16, seed=42, inverse=True)
    assert torch.allclose(x_rec, x, atol=1e-5)

    # Worst-case all-ones vector (which deterministic H_16 concentrates into 1 spike) is spread by RHT.
    ones = torch.ones(1, 16)
    rot_rht = random_hadamard_transform(ones, block_size=16, seed=7)
    assert rot_rht.abs().max().item() < 4.0


def test_mxfp4_weyl_kronecker_sr_is_unbiased() -> None:
    # Sub-grid values between E2M1 levels (0.0 and 0.5, 1.0 and 1.5, 4.0 and 6.0):
    # RTN has large systematic bias; 3D Weyl-Kronecker SR over T=256 steps is unbiased.
    base = torch.tensor([[0.18, 1.22, 2.35, 4.70] * 8], dtype=torch.float32)  # [1, 32]
    rtn = quantize_mxfp4(base, block_size=32, stochastic=False)
    rtn_bias = (rtn - base).abs().mean().item()

    acc = torch.zeros_like(base)
    steps = 256
    for t in range(steps):
        acc += quantize_mxfp4(base, block_size=32, stochastic=True, step=t)
    sr_mean = acc / float(steps)
    sr_bias = (sr_mean - base).abs().max().item()

    assert sr_bias < 0.03
    assert sr_bias < rtn_bias * 0.2


def test_mxfp4_linear_forward_backward_and_luminav_training() -> None:
    torch.manual_seed(11)
    layer = MXFP4Linear(64, 32, bias=True, fp4_block_size=32, rht_block_size=16, warn=False)
    x = torch.randn(4, 16, 64, requires_grad=True)
    target = torch.randn(4, 16, 32)
    opt = LuminaV(layer.parameters(), lr=1e-2)

    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        y = layer(x)
        loss = (y - target).pow(2).mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
    assert layer._sr_step == 5


def test_qk_clip_mha_and_gqa_bound() -> None:
    torch.manual_seed(3)
    B, S, D = 2, 16, 64
    H_q, H_kv = 4, 2
    head_dim = D // H_q
    x = torch.randn(B, S, D)

    # Construct an exploding head (head 0 scaled 25x) while heads 1..3 stay small.
    q_proj = nn.Linear(D, H_q * head_dim, bias=False)
    k_proj = nn.Linear(D, H_kv * head_dim, bias=False)
    with torch.no_grad():
        q_proj.weight[:head_dim].mul_(25.0)
        k_proj.weight[:head_dim].mul_(5.0)

    def get_qk():
        q = q_proj(x).view(B, S, H_q, head_dim).transpose(1, 2)
        k = k_proj(x).view(B, S, H_kv, head_dim).transpose(1, 2)
        return q, k

    q0, k0 = get_qk()
    s_before = compute_max_attention_logits(q0, k0, causal=True, chunk_size=4)
    # Verify chunked max logits matches materialized reference.
    k0_rep = k0.repeat_interleave(H_q // H_kv, dim=1)
    scores_ref = torch.matmul(q0, k0_rep.transpose(-2, -1)) / math.sqrt(head_dim)
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    scores_ref = scores_ref.masked_fill(mask, -float("inf"))
    assert torch.allclose(s_before, scores_ref.amax(dim=(0, 2, 3)), atol=1e-4)
    assert s_before[0].item() > 100.0

    ctrl = QKClipController(tau=50.0, alpha=0.5)
    ctrl.register_layer("attn0", q_proj, k_proj, num_q_heads=H_q, num_kv_heads=H_kv)
    ctrl.record_qk("attn0", q0, k0, causal=True, chunk_size=4)
    stats = ctrl.clip_weights()
    assert stats.clipped_heads >= 1
    assert stats.min_eta < 1.0

    q1, k1 = get_qk()
    s_after = compute_max_attention_logits(q1, k1, causal=True)
    # Clipped head 0 must be pulled to <= tau, while unclipped sibling head 1 stays unchanged.
    assert s_after[0].item() <= 50.0 + 1e-3
    assert math.isclose(s_after[1].item(), s_before[1].item(), rel_tol=1e-4, abs_tol=1e-3)


def test_qk_clip_noop_below_tau() -> None:
    w_q = torch.randn(32, 16)
    w_k = torch.randn(32, 16)
    wq_orig = w_q.clone()
    wk_orig = w_k.clone()
    clipped, min_eta = qk_clip_weights(w_q, w_k, torch.tensor([10.0, 20.0, 30.0, 40.0]), tau=100.0)
    assert clipped == 0 and min_eta == 1.0
    assert torch.equal(w_q, wq_orig) and torch.equal(w_k, wk_orig)


def test_mxfp4_nan_inf_large_step_and_qk_clip_nonfinite_guards() -> None:
    # NaN preserved, +/-inf excluded from block scale, large step stays unbiased.
    x = torch.tensor([[0.18, float("nan"), float("inf"), 1.22] + [0.18] * 28], dtype=torch.float32)
    q = quantize_mxfp4(x, block_size=32, stochastic=True, step=10_000_000)
    assert torch.isnan(q[0, 1])
    assert torch.isfinite(q[0, 0]) and torch.isfinite(q[0, 3])

    # Non-finite +inf / NaN max_logits must never blow up GQA sibling W_Q.
    w_q = torch.ones(64, 16)
    w_k = torch.ones(32, 16)
    clipped, min_eta = qk_clip_weights(
        w_q, w_k, torch.tensor([float("inf"), 10.0, float("nan"), 200.0]),
        tau=100.0, alpha=0.0, num_q_heads=4, num_kv_heads=2,
    )
    assert clipped == 1 and min_eta == pytest.approx(0.5)
    assert torch.isfinite(w_q).all() and torch.isfinite(w_k).all()
    assert w_q.abs().max().item() <= 1.0 + 1e-6
    assert w_k.abs().max().item() <= 1.0 + 1e-6
