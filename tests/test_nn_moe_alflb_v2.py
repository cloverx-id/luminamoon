from __future__ import annotations

import numpy as np
import pytest
import torch

from luminamoon.nn import RaMoE, assert_causal_no_leak


def test_ramoe_alflb_ra_sigmoid_and_shared_hidden_features() -> None:
    # Default state_dict must not contain expert_bias when loss_free_balance=False.
    moe_default = RaMoE(8, 12, 8, num_experts=4, top_k=2)
    assert "expert_bias" not in moe_default.state_dict()
    assert moe_default.aux_loss_coef == pytest.approx(0.01)

    # Validation guards for new opt-in options.
    with pytest.raises(ValueError, match="router_gate"):
        RaMoE(8, num_experts=4, top_k=2, router_gate="invalid")
    with pytest.raises(ValueError, match="bias_update_speed"):
        RaMoE(8, num_experts=4, top_k=2, loss_free_balance=True, bias_update_speed=-0.1)
    with pytest.raises(ValueError, match="hidden_features"):
        RaMoE(8, 12, num_experts=4, top_k=2, num_shared_experts=1, shared_expert_hidden_features=0)

    # ra_sigmoid routing (top_k=1 and top_k=2): autograd + float64 gradcheck + Torch/NumPy parity.
    for k in (1, 2):
        torch.manual_seed(20 + k)
        moe_sig = RaMoE(
            6,
            8,
            6,
            num_experts=4,
            top_k=k,
            num_shared_experts=1,
            shared_expert_hidden_features=16,
            router_gate="ra_sigmoid",
            loss_free_balance=True,
            bias_update_speed=0.05,
            dtype=torch.float64,
        )
        assert moe_sig.aux_loss_coef == 0.0
        assert "expert_bias" in moe_sig.state_dict()
        assert moe_sig.shared_experts[0].w_gate.out_features == 16

        # Eval mode must not mutate expert_bias and must match NumPy parity.
        moe_sig.eval()
        with torch.no_grad():
            assert moe_sig.expert_bias is not None
            moe_sig.expert_bias.copy_(torch.tensor([0.1, -0.05, 0.0, 0.02], dtype=torch.float32))
        eb_before = moe_sig.expert_bias.clone()
        x64 = torch.randn(2, 5, 6, dtype=torch.float64, requires_grad=True)
        out_pt, aux_pt = moe_sig(x64, return_aux_loss=True)
        assert float(aux_pt.item()) == 0.0
        assert torch.equal(moe_sig.expert_bias, eb_before)
        assert torch.autograd.gradcheck(lambda t: moe_sig(t), (x64,), eps=1e-6, atol=1e-4)

        out_pt.sum().backward()
        assert moe_sig.router.weight.grad is not None
        assert float(moe_sig.router.weight.grad.abs().sum().item()) > 0.0

        moe_f32 = RaMoE(
            6,
            8,
            6,
            num_experts=4,
            top_k=k,
            router_gate="ra_sigmoid",
            loss_free_balance=True,
        ).eval()
        with torch.no_grad():
            assert moe_f32.expert_bias is not None
            moe_f32.expert_bias.copy_(torch.tensor([0.15, -0.1, 0.05, -0.05]))
        x32 = torch.randn(3, 4, 6)
        y_pt = moe_f32(x32)
        y_np = moe_f32(x32.numpy())
        np.testing.assert_allclose(y_pt.detach().numpy(), y_np, atol=1e-5, rtol=1e-5)

    # ALF-LB training dynamic bias pushes overloaded experts down and underloaded experts up.
    torch.manual_seed(77)
    moe_lb = RaMoE(
        8,
        12,
        8,
        num_experts=4,
        top_k=1,
        router_gate="ra_sigmoid",
        loss_free_balance=True,
        bias_update_speed=0.25,
    )
    with torch.no_grad():
        moe_lb.router.weight.zero_()
        moe_lb.router.weight[0].fill_(3.0)
    x_skew = torch.ones(2, 8, 8)
    moe_lb.train()
    _ = moe_lb(x_skew)
    assert moe_lb.expert_bias is not None
    assert float(moe_lb.expert_bias[0].item()) == pytest.approx(-0.25, abs=1e-6)
    assert all(float(moe_lb.expert_bias[i].item()) == pytest.approx(0.25, abs=1e-6) for i in (1, 2, 3))

    # Zero-count manual update must be a no-op.
    eb_snapshot = moe_lb.expert_bias.clone()
    moe_lb.update_expert_bias(torch.zeros(4, dtype=torch.int64))
    assert torch.equal(moe_lb.expert_bias, eb_snapshot)

    # Causal leak probe must not mutate expert_bias.
    assert_causal_no_leak(moe_lb, torch.randn(2, 6, 8))
    assert torch.equal(moe_lb.expert_bias, eb_snapshot)

    # Softmax ALF-LB mode (both Torch and NumPy parity) and torch.compile fullgraph compatibility.
    moe_sm_lb = RaMoE(
        8,
        12,
        8,
        num_experts=4,
        top_k=2,
        router_gate="ra_softmax",
        loss_free_balance=True,
        bias_update_speed=0.1,
    )
    moe_sm_lb.train()
    y_sm = moe_sm_lb(torch.randn(2, 6, 8))
    assert torch.isfinite(y_sm).all()
    moe_sm_lb.eval()
    x_sm = torch.randn(3, 5, 8)
    np.testing.assert_allclose(moe_sm_lb(x_sm).detach().numpy(), moe_sm_lb(x_sm.numpy()), atol=1e-5, rtol=1e-5)

    if hasattr(torch, "compile"):
        c_moe = torch.compile(moe_sm_lb.eval().float(), backend="aot_eager", fullgraph=True)
        y_c = c_moe(torch.randn(2, 5, 8))
        assert torch.isfinite(y_c).all()
