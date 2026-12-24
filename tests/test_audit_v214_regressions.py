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


def test_quantize_fp4_2d_odd_shape_extreme_f32_transpose_invariance() -> None:
    # Odd shape (33, 33) mixes full 32x32 AVX-512 tiles and scalar edge tiles.
    w = torch.full((33, 33), 3.0e38, dtype=torch.float32)
    q1 = quantize_fp4_2d_block(w, block_size=32)
    q2 = quantize_fp4_2d_block(w.T.contiguous(), block_size=32).T
    assert torch.isfinite(q1).all()
    assert torch.equal(q1, q2)


def test_fused_pipeline_accepts_string_tensor_directly() -> None:
    from luminamoon.data import FusedPipeline, StringTensor, fused_process_batch

    st = StringTensor.from_list(["  hello world  ", "  second record  "])
    out1 = fused_process_batch(st)
    pipe = FusedPipeline()
    out2 = pipe(st)
    out3, idxs = pipe.process_indexed(st)
    assert out1.to_list() == ["hello world", "second record"]
    assert out2.to_list() == ["hello world", "second record"]
    assert out3.to_list() == ["hello world", "second record"]
    assert idxs == [0, 1]


def test_sequence_packer_buffer_isolation_and_load_state_validation() -> None:
    import numpy as np
    import pytest
    from luminamoon.data import SequencePacker

    buf = np.array([10, 20, 30, 40], dtype=np.int64)
    packer = SequencePacker(batch_size=1, seq_len=8, mode="best_fit")
    packer.add_document(buf)
    # Mutating caller buffer after add_document must not corrupt buffered segment.
    buf[:] = 999
    batches = list(packer.flush())
    assert batches[0].input_ids[0, :4].tolist() == [10, 20, 30, 40]

    # Mode mismatch on load_state must fail loudly.
    p_cont = SequencePacker(batch_size=1, seq_len=4, mode="continue")
    p_cont.add_document([1, 2, 3, 4, 5, 6])
    snap = p_cont.snapshot_state()
    assert snap is not None
    with pytest.raises(ValueError, match="mode"):
        SequencePacker(batch_size=1, seq_len=4, mode="best_fit").load_state(snap)

    # offset == len(seg.tokens) in continue lane snapshot must be rejected.
    bad_snap = {
        "mode": "continue",
        "window": [],
        "ready_rows": [],
        "open_concat_row": None,
        "continue_ready": [],
        "continue_sched": {
            "pending": [],
            "lanes": [
                {
                    "seg": {"tokens": [1, 2, 3], "source_name": "x", "row_idx": 0},
                    "offset": 3,
                    "chunk_index": 1,
                }
            ],
        },
    }
    with pytest.raises(ValueError, match="offset"):
        SequencePacker(batch_size=1, seq_len=4, mode="continue").load_state(bad_snap)
