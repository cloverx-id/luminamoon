from __future__ import annotations

import torch

from luminamoon.experimental.nn import TMac2BitLinear, quantize_fp4_2d_block


def test_tmac_2bit_gemv_zero_in_features_no_ub() -> None:
    import luminamoon.optimizer._luminamoon_optimizer_rs as rs

    x = torch.empty((2, 0), dtype=torch.float32)
    pw = torch.empty((16, 0), dtype=torch.uint8)
    scales = torch.ones((16,), dtype=torch.float32)
    bias = torch.arange(16, dtype=torch.float32)
    out = torch.empty((2, 16), dtype=torch.float32)
    rs.tmac_2bit_gemv_batch_f32_pyo3(x, pw, scales, bias, out, 2, 0, 16)
    torch.testing.assert_close(out, bias.unsqueeze(0).expand(2, 16))


def test_quantize_fp4_2d_block_nan_and_inf_finite_lane_preservation() -> None:
    w = torch.linspace(-2.0, 2.0, 32 * 32, dtype=torch.float32).reshape(32, 32)
    w_clean = w.clone()
    w[0, 0] = float("nan")
    w[0, 1] = float("inf")
    w[0, 2] = float("-inf")

    q = quantize_fp4_2d_block(w, block_size=32)
    q_clean = quantize_fp4_2d_block(w_clean, block_size=32)

    assert torch.isnan(q[0, 0])
    # Finite lanes in the same 32x32 tile must not collapse to zero because of NaN/Inf.
    finite_mask = torch.isfinite(w)
    assert float(q[finite_mask].abs().max()) > 1.0
    torch.testing.assert_close(q[finite_mask], q_clean[finite_mask], atol=1e-5, rtol=1e-5)


def test_quantize_fp4_2d_block_eager_fallback_nan_inf_and_stochastic(monkeypatch) -> None:
    import luminamoon.nn._simd_ops as simd_ops

    # Force the pure-PyTorch eager path regardless of Rust/Triton availability.
    monkeypatch.setattr(simd_ops, "_cpu_quantize_fp4_2d", lambda *args, **kwargs: None)

    w = torch.linspace(-2.0, 2.0, 32 * 32, dtype=torch.float32).reshape(32, 32)
    w_clean = w.clone()
    w[0, 0] = float("nan")
    w[0, 1] = float("inf")
    w[0, 2] = float("-inf")

    q_det = quantize_fp4_2d_block(w, block_size=32, stochastic=False)
    q_clean = quantize_fp4_2d_block(w_clean, block_size=32, stochastic=False)
    finite_mask = torch.isfinite(w)
    assert torch.isnan(q_det[0, 0])
    assert torch.isfinite(q_det[0, 1]) and float(q_det[0, 1]) > 0.0
    assert torch.isfinite(q_det[0, 2]) and float(q_det[0, 2]) < 0.0
    torch.testing.assert_close(q_det[finite_mask], q_clean[finite_mask], atol=1e-5, rtol=1e-5)

    torch.manual_seed(0)
    q_stoch = quantize_fp4_2d_block(w, block_size=32, stochastic=True)
    assert torch.isnan(q_stoch[0, 0])
    assert torch.isfinite(q_stoch[finite_mask]).all()
    assert float(q_stoch[finite_mask].abs().max()) > 1.0


def test_tmac_2bit_linear_basic_forward_cpu() -> None:
    layer = TMac2BitLinear(32, 16, bias=True, warn=False)
    x = torch.randn(4, 32, dtype=torch.float32)
    y = layer(x)
    assert y.shape == (4, 16)
    assert torch.isfinite(y).all()
