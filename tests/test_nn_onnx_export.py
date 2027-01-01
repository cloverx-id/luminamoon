"""Tests for clean, guard-free ONNX export of Ra-family activations and RaNorm."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from luminamoon.nn import (
    RaGELU,
    RaGLU,
    RaNorm,
    RaSwiGLU,
    RaTanh,
    pos_ra_gate,
    ra_gelu,
    ra_glu,
    ra_swiglu,
    ra_tanh,
)


def test_onnx_export_paths_match_eager_numerics() -> None:
    torch.manual_seed(42)
    x = torch.randn(4, 16, 32, dtype=torch.float32) * 3.0
    g = torch.randn(4, 16, 32, dtype=torch.float32) * 3.0
    u = torch.randn(4, 16, 32, dtype=torch.float32) * 2.0

    norm = RaNorm(32).eval()

    ref_tanh = ra_tanh(x, b=1.5)
    ref_gelu = ra_gelu(x)
    ref_gate = pos_ra_gate(x, b=1.25)
    ref_swiglu = ra_swiglu(g, u, b=1.0)
    ref_glu = ra_glu(g, u, b=1.5)
    ref_norm = norm(x)

    with patch("torch.onnx.is_in_onnx_export", return_value=True):
        onnx_tanh = ra_tanh(x, b=1.5)
        onnx_gelu = ra_gelu(x)
        onnx_gate = pos_ra_gate(x, b=1.25)
        onnx_swiglu = ra_swiglu(g, u, b=1.0)
        onnx_glu = ra_glu(g, u, b=1.5)
        onnx_norm = norm(x)

    assert torch.allclose(onnx_tanh, ref_tanh, atol=1e-5, rtol=1e-5)
    assert torch.allclose(onnx_gelu, ref_gelu, atol=1e-5, rtol=1e-5)
    assert torch.allclose(onnx_gate, ref_gate, atol=1e-5, rtol=1e-5)
    assert torch.allclose(onnx_swiglu, ref_swiglu, atol=1e-5, rtol=1e-5)
    assert torch.allclose(onnx_glu, ref_glu, atol=1e-5, rtol=1e-5)
    assert torch.allclose(onnx_norm, ref_norm, atol=1e-5, rtol=1e-5)


def test_real_onnx_export_omits_isinf_and_where_guards(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = RaNorm(32)
            self.gelu = RaGELU()
            self.tanh = RaTanh(b=1.5)
            self.swiglu = RaSwiGLU(32, 64, 32)
            self.glu = RaGLU(32, 64, 32, b=1.25)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            h = self.gelu(h) + self.tanh(h) + pos_ra_gate(h, b=1.2)
            return self.swiglu(h) + self.glu(h)

    torch.manual_seed(7)
    model = _Block().eval()
    x = torch.randn(2, 8, 32, dtype=torch.float32)
    with torch.no_grad():
        ref = model(x).numpy()

    onnx_path = tmp_path / "ra_block.onnx"
    torch.onnx.export(
        model,
        (x,),
        str(onnx_path),
        input_names=["x"],
        output_names=["y"],
        opset_version=18,
        dynamo=False,
    )

    loaded = onnx.load(str(onnx_path))
    onnx.checker.check_model(loaded)
    op_types = {node.op_type for node in loaded.graph.node}
    assert "IsInf" not in op_types
    assert "Where" not in op_types

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": x.numpy()})[0]
    assert torch.allclose(torch.from_numpy(got), torch.from_numpy(ref), atol=1e-4, rtol=1e-4)


def test_ra_softmax_and_ra_attention_onnx_export_omit_guards(tmp_path: Path) -> None:
    from luminamoon.nn import ra_attention, ra_softmax

    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    class _AttnBlock(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return ra_attention(q, k, v, is_causal=False) + ra_softmax(q, dim=-1)

    torch.manual_seed(17)
    q = torch.randn(2, 4, 16, 32, dtype=torch.float32)
    k = torch.randn(2, 4, 16, 32, dtype=torch.float32)
    v = torch.randn(2, 4, 16, 32, dtype=torch.float32)
    model = _AttnBlock().eval()
    with torch.no_grad():
        ref = model(q, k, v).numpy()

    onnx_path = tmp_path / "ra_attn.onnx"
    torch.onnx.export(
        model,
        (q, k, v),
        str(onnx_path),
        input_names=["q", "k", "v"],
        output_names=["y"],
        opset_version=18,
        dynamo=False,
    )

    loaded = onnx.load(str(onnx_path))
    onnx.checker.check_model(loaded)
    op_types = {node.op_type for node in loaded.graph.node}
    assert "IsInf" not in op_types
    assert "IsNaN" not in op_types
    assert "Where" not in op_types

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"q": q.numpy(), "k": k.numpy(), "v": v.numpy()})[0]
    assert torch.allclose(torch.from_numpy(got), torch.from_numpy(ref), atol=1e-4, rtol=1e-4)


def test_qrope_and_qrope2d_bypass_custom_ops_during_onnx_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from luminamoon.nn import QRoPE, QRoPE2D
    import luminamoon.nn.position as pos_mod
    import luminamoon.nn.position_2d as pos2d_mod

    def _boom(*args, **kwargs):
        raise AssertionError("CUDA/Triton custom op must not run during ONNX export")

    monkeypatch.setattr(pos_mod, "compiled_qrope", _boom)
    monkeypatch.setattr(pos_mod, "compiled_qrope_qk", _boom)
    monkeypatch.setattr(pos2d_mod, "compiled_qrope_qk", _boom)
    monkeypatch.setattr(pos_mod, "_is_onnx_export", lambda: True)
    monkeypatch.setattr(pos2d_mod, "_is_onnx_export", lambda: True)
    monkeypatch.setattr(pos_mod, "_is_torch_compiling", lambda: True)
    monkeypatch.setattr(pos2d_mod, "_is_torch_compiling", lambda: True)

    torch.manual_seed(11)
    q = torch.randn(2, 4, 16, 32, dtype=torch.float32)
    k = torch.randn(2, 4, 16, 32, dtype=torch.float32)

    r1 = QRoPE(head_dim=32).eval()
    r2 = QRoPE2D(head_dim=32).eval()
    q1_onx, k1_onx = r1.apply_qk(q, k)
    q2_onx, k2_onx = r2.apply_qk(q, k, grid_hw=(4, 4), stride=16.0)

    monkeypatch.setattr(pos_mod, "_is_onnx_export", lambda: False)
    monkeypatch.setattr(pos2d_mod, "_is_onnx_export", lambda: False)
    monkeypatch.setattr(pos_mod, "_is_torch_compiling", lambda: False)
    monkeypatch.setattr(pos2d_mod, "_is_torch_compiling", lambda: False)
    q1_ref, k1_ref = r1.apply_qk(q, k)
    q2_ref, k2_ref = r2.apply_qk(q, k, grid_hw=(4, 4), stride=16.0)

    assert torch.allclose(q1_onx, q1_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(k1_onx, k1_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(q2_onx, q2_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(k2_onx, k2_ref, atol=1e-6, rtol=1e-6)

    monkeypatch.undo()
    onnx = pytest.importorskip("onnx")

    class _QRoPE2DBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rope = QRoPE2D(head_dim=32)

        def forward(self, q_in: torch.Tensor, k_in: torch.Tensor) -> torch.Tensor:
            qr, kr = self.rope.apply_qk(q_in, k_in, grid_hw=(4, 4), stride=16.0)
            return qr + kr

    block = _QRoPE2DBlock().eval()
    onnx_path = tmp_path / "qrope2d.onnx"
    torch.onnx.export(
        block,
        (q, k),
        str(onnx_path),
        input_names=["q", "k"],
        output_names=["y"],
        opset_version=18,
        dynamo=False,
    )
    assert len(block.rope._trig_cache) == 0
    onnx.checker.check_model(onnx.load(str(onnx_path)))
