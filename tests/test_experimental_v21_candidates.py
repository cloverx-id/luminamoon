"""Unit and parity tests for v2.1.0 Wave 1 experimental candidates."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

from luminamoon.data.quality import QualityFilter
from luminamoon.experimental.data import AdaptiveQualityFilter
from luminamoon.experimental.nn import DynamicRaErf, ra_erf
from luminamoon.experimental.optimizer import LuminaVExperimentalV21


def test_ra_erf_accuracy_gradcheck_extreme_and_numpy_parity() -> None:
    xs = torch.linspace(-10.0, 10.0, 2001, dtype=torch.float64)
    err = (ra_erf(xs) - torch.erf(xs)).abs().max().item()
    assert err < 5e-4, f"Expected max abs err < 5e-4 vs torch.erf, got {err:.6e}"

    z_gc = torch.tensor([-2.5, -0.7, -0.05, 0.05, 0.7, 2.5], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: ra_erf(t), (z_gc,), eps=1e-6, atol=1e-5)

    # Exact C^1 autograd slope at x == 0.0 must equal 4 * _A1 (not dead 0.0 from abs backward).
    z_zero = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    ra_erf(z_zero).sum().backward()
    assert z_zero.grad is not None and z_zero.grad.item() == pytest.approx(4.0 * 0.278393, rel=1e-6)

    # Non-floating inputs promote cleanly to float32; complex tensors raise TypeError.
    int_out = ra_erf(torch.tensor([-1, 0, 1], dtype=torch.int64))
    assert int_out.dtype == torch.float32 and torch.allclose(int_out, ra_erf(torch.tensor([-1.0, 0.0, 1.0])))
    with pytest.raises(TypeError):
        ra_erf(torch.tensor([1.0 + 1.0j]))
    assert np.isfinite(ra_erf(1.0))

    ext = torch.tensor([-1e30, -1e6, 0.0, 1e6, 1e30, float("nan")], dtype=torch.float32)
    y_ext = ra_erf(ext)
    assert torch.isfinite(y_ext[:-1]).all()
    assert y_ext[0].item() == pytest.approx(-1.0)
    assert y_ext[4].item() == pytest.approx(1.0)
    assert math.isnan(y_ext[-1].item())

    arr = xs.numpy().astype(np.float32)
    np_out = ra_erf(arr)
    th_out = ra_erf(torch.from_numpy(arr)).numpy()
    assert np.allclose(np_out, th_out, atol=1e-6)


def test_dynamic_ra_erf_layer_torch_and_numpy_parity() -> None:
    layer = DynamicRaErf(16, alpha_init=0.6, shift_init=-0.1, warn=False)
    x = torch.randn(2, 4, 16, requires_grad=True)
    y = layer(x)
    assert y.shape == x.shape
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.alpha.grad is not None and layer.shift.grad is not None

    # Compare NumPy forward against PyTorch forward with identical weights.
    y_np = layer(x.detach().numpy())
    assert np.allclose(y_np, y.detach().numpy(), atol=1e-5)


@pytest.mark.parametrize("buffer", ["1", "t2"])
@pytest.mark.parametrize("cautious", [False, True, "off", "full", "momentum"])
def test_luminav_experimental_v21_cautious_modes_and_validation(
    buffer: str,
    cautious: bool | str,
) -> None:
    torch.manual_seed(42)
    w_star = torch.randn(32, 32) * 0.5
    p = nn.Parameter(torch.randn(32, 32))
    opt = LuminaVExperimentalV21(
        [p],
        lr=3e-2,
        buffer=buffer,  # type: ignore[arg-type]
        cautious=cautious,  # type: ignore[arg-type]
        warn=False,
    )
    init_loss = (p.detach() - w_star).pow(2).mean().item()
    for _ in range(30):
        opt.zero_grad()
        (p - w_star).pow(2).mean().backward()
        opt.step()
    final_loss = (p.detach() - w_star).pow(2).mean().item()
    assert torch.isfinite(p).all()
    assert final_loss < init_loss * 0.5

    for bad in ("none", "false", "unknown"):
        with pytest.raises(ValueError):
            LuminaVExperimentalV21([p], cautious=bad, warn=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        opt.add_param_group({"params": [nn.Parameter(torch.zeros(4))], "buffer": "invalid"})
    # Zero-gradient weight-decay ECO must not trigger phantom jumps (scale_ref floored at eps, not 1e-4).
    p_zero = nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    opt_z = LuminaVExperimentalV21([p_zero], lr=3e-4, weight_decay=0.08, buffer="t2", eco_feedback=True, stochastic_rounding=False, warn=False)
    for _ in range(3):
        p_zero.grad = torch.zeros(16, dtype=torch.bfloat16)
        opt_z.step()
    assert (p_zero.detach().float() - 1.0).abs().max().item() < 1e-2


def test_luminav_experimental_v21_decoupled_beta2_and_eco_feedback() -> None:
    # 1. Decoupled beta2 on 1-buffer TD-CLM uses 0 extra state tensors (only 'm' + 'step').
    torch.manual_seed(77)
    w_star = torch.randn(64) * 0.5
    p1 = nn.Parameter(torch.randn(64))
    opt1 = LuminaVExperimentalV21([p1], lr=2e-2, buffer="1", beta2_state=0.98, cautious=False, warn=False)
    for _ in range(25):
        opt1.zero_grad()
        (p1 - w_star).pow(2).mean().backward()
        opt1.step()
    assert set(opt1.state[p1].keys()) == {"step", "m"}
    assert torch.isfinite(p1).all()

    # 2. Zero-memory ECO error-feedback injects exact-sign residual into m and lowers late-cosine BF16 MSE.
    p_base = nn.Parameter(torch.full((16,), 1.0, dtype=torch.bfloat16))
    p_eco = nn.Parameter(torch.full((16,), 1.0, dtype=torch.bfloat16))
    opt_b = LuminaVExperimentalV21([p_base], lr=1e-3, weight_decay=0.0, buffer="t2", bound=False, eco_feedback=False, stochastic_rounding=False, warn=False)
    opt_e = LuminaVExperimentalV21([p_eco], lr=1e-3, weight_decay=0.0, buffer="t2", bound=False, eco_feedback=True, eco_alpha=0.5, stochastic_rounding=False, warn=False)
    p_base.grad = torch.full((16,), 0.5, dtype=torch.bfloat16)
    p_eco.grad = torch.full((16,), 0.5, dtype=torch.bfloat16)
    opt_b.step()
    opt_e.step()
    # Positive grad tries to move 1.0 -> 0.999, which rounds back up to 1.0 in BF16 (quant_err > 0 -> m_eco > m_base).
    assert (opt_e.state[p_eco]["m"] > opt_b.state[p_base]["m"]).all()

    torch.manual_seed(99)
    target = torch.randn(256, dtype=torch.float32) * 0.5
    w_init = torch.randn(256, dtype=torch.bfloat16)
    noises = [torch.randn(256) * 0.05 for _ in range(600)]
    losses = {}
    for eco in (False, True):
        p = nn.Parameter(w_init.clone())
        opt = LuminaVExperimentalV21(
            [p],
            lr=2e-2,
            betas=(0.9, 0.99),
            weight_decay=0.0,
            buffer="t2",
            bound=False,
            cautious=False,
            eco_feedback=eco,
            eco_alpha=0.5,
            stochastic_rounding=False,
            warn=False,
        )
        for t in range(1, 601):
            opt.param_groups[0]["lr"] = 2e-4 + 0.5 * (2e-2 - 2e-4) * (1.0 + math.cos(math.pi * t / 600))
            opt.zero_grad()
            p.grad = ((p.detach().float() - target) + noises[t - 1]).to(torch.bfloat16)
            opt.step()
        losses[eco] = (p.detach().float() - target).pow(2).mean().item()
        assert torch.isfinite(p).all()
        assert set(opt.state[p].keys()) == {"step", "m", "s"}
    assert losses[True] < losses[False], f"Expected ECO feedback to lower BF16 MSE: {losses}"


def test_luminav_experimental_v21_buffer1_matches_production_tdclm_baseline() -> None:
    from luminamoon.optimizer import LuminaV

    torch.manual_seed(17)
    init = torch.randn(32, dtype=torch.float32)
    p_prod = nn.Parameter(init.clone())
    p_exp = nn.Parameter(init.clone())

    opt_prod = LuminaV(
        [p_prod],
        lr=3e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.05,
        lam=0.3,
        buffer="t1",
        cautious=False,
        bound=True,
        stochastic_rounding=False,
        execution="eager",
    )
    opt_exp = LuminaVExperimentalV21(
        [p_exp],
        lr=3e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.05,
        lam=0.3,
        buffer="1",
        cautious=False,
        beta2_state=None,
        eco_feedback=False,
        bound=True,
        stochastic_rounding=False,
        warn=False,
    )
    for step_idx in range(10):
        g = torch.randn(32, dtype=torch.float32) * (0.2 if step_idx % 3 else 1.5)
        p_prod.grad = g.clone()
        p_exp.grad = g.clone()
        opt_prod.step()
        opt_exp.step()
    torch.testing.assert_close(p_exp.detach(), p_prod.detach(), atol=1e-6, rtol=1e-6)


def test_luminav_experimental_v21_fp16_load_state_dict_preserves_fp32_state() -> None:
    p = nn.Parameter(torch.randn(8, 8, dtype=torch.float16))
    p.grad = torch.full((8, 8), 1e-4, dtype=torch.float16)
    opt = LuminaVExperimentalV21([p], lr=1e-3, buffer="t2", fp16_b_safe_ratio=0.02, warn=False)
    opt.step()
    tiny_s = torch.full((8, 8), 1e-10, dtype=torch.float32)
    opt.state[p]["s"] = tiny_s.clone()
    sd = opt.state_dict()

    opt2 = LuminaVExperimentalV21([p], lr=1e-3, buffer="t2", fp16_b_safe_ratio=0.02, warn=False)
    opt2.load_state_dict(sd)
    assert opt2.state[p]["s"].dtype == torch.float32
    assert torch.equal(opt2.state[p]["s"], tiny_s)


def test_adaptive_quality_filter_reorders_cheap_high_reject_first_and_matches_exact_output() -> None:
    def slow_low_reject(text: str) -> bool:
        time.sleep(0.0002)
        return "FORBIDDEN_RARE" not in text

    def fast_high_reject(text: str) -> bool:
        return not text.startswith("SPAM:")

    qf = QualityFilter(min_chars=10)
    af = AdaptiveQualityFilter(
        predicates=[("slow_low", slow_low_reject), ("fast_high", fast_high_reject)],
        quality_filter=qf,
        reorder_every=20,
        warn=False,
    )

    docs = [
        f"SPAM: junk message number {i} with enough length" if (i % 5 != 0) else f"Valid clean technical document {i} with details."
        for i in range(40)
    ]
    out_adaptive = af.filter_batch(docs)
    out_ref = [d for d in docs if qf.is_high_quality(d) and slow_low_reject(d) and fast_high_reject(d)]
    assert out_adaptive == out_ref
    assert af.is_high_quality(docs[0]) == (qf.is_high_quality(docs[0]) and slow_low_reject(docs[0]) and fast_high_reject(docs[0]))
    # After reordering at doc 20, fast_high should rank ahead of slow_low.
    order = af.current_order
    assert order.index("fast_high") < order.index("slow_low"), f"Expected fast_high before slow_low, got {order}"
    stats = af.filter_stats()
    assert len(stats) == 3
