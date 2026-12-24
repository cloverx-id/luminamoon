from __future__ import annotations

import pytest
import torch

from luminamoon.nn import QRoPE2D


def test_qrope2d_norm_preservation_and_shift_invariance() -> None:
    torch.manual_seed(0)
    rope = QRoPE2D(head_dim=32, base=10000.0, freq_ratio=1.0)
    q = torch.randn(2, 4, 20, 32, dtype=torch.float32)
    k = torch.randn(2, 4, 20, 32, dtype=torch.float32)

    q_rot, k_rot = rope.apply_qk(q, k, grid_hw=(4, 5), stride=16.0)
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5, rtol=1e-5)

    # Shifted coordinates must yield identical attention inner products.
    ys = torch.arange(4, dtype=torch.float32) * 16.0
    xs = torch.arange(5, dtype=torch.float32) * 16.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gy_s = (gy + 128.0).reshape(-1)
    gx_s = (gx + 256.0).reshape(-1)
    q_shift, k_shift = rope.apply_qk(q, k, y_coords=gy_s, x_coords=gx_s)

    scores_base = torch.matmul(q_rot, k_rot.transpose(-1, -2))
    scores_shift = torch.matmul(q_shift, k_shift.transpose(-1, -2))
    torch.testing.assert_close(scores_base, scores_shift, atol=1e-4, rtol=1e-4)


def test_qrope2d_per_batch_coords_and_autograd() -> None:
    torch.manual_seed(1)
    rope = QRoPE2D(head_dim=16, base=1000.0)
    q = torch.randn(2, 3, 12, 16, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 3, 12, 16, dtype=torch.float64, requires_grad=True)
    yc = torch.randint(0, 32, (2, 12), dtype=torch.float64)
    xc = torch.randint(0, 32, (2, 12), dtype=torch.float64)

    q_out, k_out = rope.apply_qk(q, k, y_coords=yc, x_coords=xc)
    q_fwd = rope(q, y_coords=yc, x_coords=xc)
    torch.testing.assert_close(q_out, q_fwd, atol=1e-12, rtol=1e-12)

    loss = (q_out * k_out).sum()
    loss.backward()
    assert q.grad is not None and k.grad is not None
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all()


def test_qrope2d_bfloat16_and_validation_errors() -> None:
    rope = QRoPE2D(head_dim=32)
    x = torch.randn(1, 2, 16, 32, dtype=torch.bfloat16)
    y = rope(x, grid_hw=(4, 4))
    assert y.dtype == torch.bfloat16
    assert y.shape == x.shape

    with pytest.raises(ValueError, match="divisible by 4"):
        QRoPE2D(head_dim=30)
    with pytest.raises(ValueError, match="H \\* W == seq_len"):
        rope(x, grid_hw=(3, 5))
    with pytest.raises(ValueError, match="not both"):
        yc = torch.zeros(16)
        rope(x, grid_hw=(4, 4), y_coords=yc, x_coords=yc)
