"""Tests for 2D per-batch `(B, S)` position IDs in `QRoPE`, `qrope`, and Triton kernels."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    sys.path.insert(0, str(ROOT_PYTHON))

from luminamoon.data import SequencePacker
from luminamoon.nn import QRoPE, qrope
from luminamoon.nn.position import _qrope_eager


class TestQRoPE2DPositionIds:
    """Verify per-batch `(B, S)` position_ids across eager, CPU SIMD, autograd, and packed batches."""

    def test_forward_and_apply_qk_match_per_row_1d_oracle(self) -> None:
        torch.manual_seed(101)
        rope = QRoPE(head_dim=32, max_seq_len=64)
        B, H_q, H_k, S, D = 3, 6, 2, 12, 32
        q = torch.randn(B, H_q, S, D, requires_grad=True)
        k = torch.randn(B, H_k, S, D, requires_grad=True)
        # Packed-document style per-row positions, including offsets past initial max_seq_len.
        pos_2d = torch.tensor(
            [
                [0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2],
                [70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81],
                [0, 1, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        )

        q_out = rope(q, offset=pos_2d)
        q_qk, k_qk = rope.apply_qk(q, k, offset=pos_2d)
        assert torch.allclose(q_out, q_qk, atol=1e-6, rtol=1e-5)

        ref_q = torch.cat([rope(q[b : b + 1].detach(), offset=pos_2d[b]) for b in range(B)], dim=0)
        ref_k = torch.cat([rope(k[b : b + 1].detach(), offset=pos_2d[b]) for b in range(B)], dim=0)
        assert torch.allclose(q_qk, ref_q, atol=1e-6, rtol=1e-5)
        assert torch.allclose(k_qk, ref_k, atol=1e-6, rtol=1e-5)

        # Verify norm preservation and backward gradients match per-row 1D backward.
        assert torch.allclose(q_qk.norm(dim=-1), q.detach().norm(dim=-1), atol=1e-5)
        gq = torch.randn_like(q_qk)
        gk = torch.randn_like(k_qk)
        (q_qk * gq).sum().add((k_qk * gk).sum()).backward()

        q_ref_grad = []
        for b in range(B):
            qb = q.detach()[b : b + 1].clone().requires_grad_(True)
            (rope(qb, offset=pos_2d[b]) * gq[b : b + 1]).sum().backward()
            assert qb.grad is not None
            q_ref_grad.append(qb.grad)
        assert q.grad is not None and torch.allclose(q.grad, torch.cat(q_ref_grad, dim=0), atol=1e-6, rtol=1e-5)

    def test_packed_token_batch_position_ids_plug_directly_into_qrope(self) -> None:
        torch.manual_seed(109)
        packer = SequencePacker(batch_size=2, seq_len=16, mode="best_fit", pack_window=6)
        for i in range(6):
            packer.add_document(list(range(10 + i, 10 + i + 5 + (i % 4))), row_idx=i)
        batch = packer.pop_ready_batches()[0]

        rope = QRoPE(head_dim=16, max_seq_len=32)
        q = torch.randn(2, 4, 16, 16)
        k = torch.randn(2, 2, 16, 16)
        q_rot, k_rot = rope.apply_qk(q, k, offset=batch.position_ids)
        assert q_rot.shape == q.shape and k_rot.shape == k.shape
        assert torch.isfinite(q_rot).all() and torch.isfinite(k_rot).all()

        # Verify each packed batch row matches applying its 1D position_ids individually.
        for b in range(2):
            ref_q = rope(q[b : b + 1], offset=batch.position_ids[b])
            assert torch.allclose(q_rot[b : b + 1], ref_q, atol=1e-6)

    def test_singleton_2d_broadcast_and_functional_qrope(self) -> None:
        torch.manual_seed(113)
        rope = QRoPE(head_dim=16, max_seq_len=32)
        x = torch.randn(3, 2, 8, 16)
        pos_1d = torch.arange(8, dtype=torch.long)
        pos_1xS = pos_1d.unsqueeze(0)
        assert torch.allclose(rope(x, offset=pos_1d), rope(x, offset=pos_1xS), atol=1e-6)

        pos_2d = torch.stack([pos_1d, pos_1d + 3, pos_1d + 5], dim=0)
        cl, sl, cr, sr = rope._lookup_trig(8, x.device, pos_2d, batch_size=3)
        assert cl.shape == (3, 8, 4)
        out_3d = qrope(x, cl, sl, cr, sr)
        out_4d = qrope(x, cl.unsqueeze(1), sl.unsqueeze(1), cr.unsqueeze(1), sr.unsqueeze(1))
        out_eager = _qrope_eager(x, cl, sl, cr, sr, sign=1.0)
        assert torch.allclose(out_3d, out_4d, atol=1e-6)
        assert torch.allclose(out_3d, out_eager, atol=1e-6)

    def test_gradcheck_double_precision_2d_positions(self) -> None:
        torch.manual_seed(127)
        rope = QRoPE(head_dim=8, max_seq_len=32)
        x = torch.randn(2, 2, 6, 8, dtype=torch.float64, requires_grad=True)
        pos_2d = torch.tensor([[0, 1, 2, 0, 1, 2], [4, 5, 6, 7, 0, 1]], dtype=torch.long)
        assert torch.autograd.gradcheck(lambda inp: rope(inp, offset=pos_2d), (x,), eps=1e-6, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_low_precision_and_torch_compile_2d_positions(self, dtype: torch.dtype) -> None:
        torch.manual_seed(131)
        rope = QRoPE(head_dim=16, max_seq_len=32)
        x = torch.randn(2, 4, 8, 16, dtype=dtype, requires_grad=True)
        pos_2d = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3], [5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long)
        y = rope(x, offset=pos_2d)
        assert y.dtype == dtype and torch.isfinite(y).all()
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

        compiled = torch.compile(rope, backend="eager")
        x_f32 = torch.randn(2, 4, 8, 16)
        assert torch.allclose(compiled(x_f32, offset=pos_2d), rope(x_f32, offset=pos_2d), atol=1e-6)

    def test_validation_errors(self) -> None:
        rope = QRoPE(head_dim=16, max_seq_len=32)
        x = torch.randn(2, 4, 8, 16)
        with pytest.raises(ValueError, match="integer dtype"):
            rope(x, offset=torch.zeros(2, 8, dtype=torch.float32))
        with pytest.raises(ValueError, match="integer dtype"):
            rope(x, offset=torch.zeros(2, 8, dtype=torch.bool))
        with pytest.raises(ValueError, match="integer dtype"):
            rope(x, offset=torch.zeros(2, 8, dtype=torch.complex64))
        with pytest.raises(ValueError, match="2D tensor offset"):
            rope(x, offset=torch.zeros(3, 8, dtype=torch.long))
        with pytest.raises(ValueError, match="Tensor offset"):
            rope(x, offset=torch.zeros(2, 1, 8, dtype=torch.long))
        with pytest.raises(ValueError, match=">= 0"):
            rope(x, offset=torch.tensor([[0, -1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]]))
        with pytest.raises(ValueError, match="share batch size"):
            rope.apply_qk(torch.randn(2, 4, 8, 16), torch.randn(3, 2, 8, 16), offset=torch.zeros(2, 8, dtype=torch.long))
        cl = torch.ones(2, 8, 4)
        cl_shared = torch.ones(8, 4)
        with pytest.raises(ValueError, match="all be shared"):
            qrope(x, cl, cl_shared, cl, cl)

    def test_triton_qrope_kernels_compile_ptx_with_batch_stride(self) -> None:
        triton = pytest.importorskip("triton")
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        from luminamoon.nn.kernels import position as pos_k

        target = GPUTarget("cuda", 89, 32)
        src_single = ASTSource(
            fn=pos_k._qrope_spin4_kernel,
            signature={
                "x_ptr": "*fp16", "out_ptr": "*fp16",
                "cos_l_ptr": "*fp32", "sin_l_ptr": "*fp32", "cos_r_ptr": "*fp32", "sin_r_ptr": "*fp32",
                "n_rows": "i32", "heads": "i32", "seq_len": "i32", "num_quaternions": "i32",
                "stride_xb": "i32", "stride_xh": "i32", "stride_xs": "i32", "stride_out_row": "i32",
                "stride_trig_b": "i32", "stride_trig": "i32",
            },
            constexprs={"SIGN": 1.0, "BLOCK_Q": 16, "ROWS_PER_CTA": 16},
        )
        assert len(triton.compile(src_single, target=target, options={"enable_fp_fusion": True}).asm["ptx"]) > 0

        src_qk = ASTSource(
            fn=pos_k._qrope_spin4_qk_kernel,
            signature={
                "q_ptr": "*bf16", "k_ptr": "*bf16", "oq_ptr": "*bf16", "ok_ptr": "*bf16",
                "cos_l_ptr": "*fp32", "sin_l_ptr": "*fp32", "cos_r_ptr": "*fp32", "sin_r_ptr": "*fp32",
                "n_rows_q": "i32", "n_rows_k": "i32", "heads_q": "i32", "heads_k": "i32",
                "seq_len": "i32", "num_quaternions": "i32",
                "sqb": "i32", "sqh": "i32", "sqs": "i32", "skb": "i32", "skh": "i32", "sks": "i32",
                "soq_row": "i32", "sok_row": "i32", "stride_trig_b": "i32", "stride_trig": "i32",
            },
            constexprs={"SIGN": 1.0, "BLOCK_Q": 16, "ROWS_PER_CTA": 16},
        )
        assert len(triton.compile(src_qk, target=target, options={"enable_fp_fusion": True}).asm["ptx"]) > 0
