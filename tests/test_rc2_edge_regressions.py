"""Regression tests for v2.0.0rc2 post-merge fixes across data, optimizer, nn, and tooling."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import luminamoon
from luminamoon.data import ResumablePipeline, StreamDeduplicator
from luminamoon.data.fallbacks import serialize_table_to_bytes
from luminamoon.nn import LinearCrossEntropy, pos_ra_gate, ra_gelu, ra_tanh
from luminamoon.optimizer import LuminaV


def test_resumable_pipeline_in_loop_state_dict_and_uncommitted_break_with_prefetch() -> None:
    docs = [f"doc_{i:04d} payload text" for i in range(40)]
    pipe = ResumablePipeline(
        source=docs,
        batch_size=4,
        prefetch_batches=4,
        deduplicator=StreamDeduplicator(),
        return_string_tensor=False,
    )
    consumed: list[str] = []
    snap: dict | None = None
    for idx, batch in enumerate(pipe):
        assert isinstance(batch, list)
        consumed.extend(batch)
        pipe.commit()
        if idx == 1:
            snap = pipe.state_dict()
            break

    assert snap is not None
    assert snap["current_row"] == 8
    assert snap["emitted_samples"] == 8

    pipe2 = ResumablePipeline(
        source=docs,
        batch_size=4,
        prefetch_batches=4,
        deduplicator=StreamDeduplicator(),
        return_string_tensor=False,
    )
    pipe2.load_state_dict(snap)
    resumed: list[str] = []
    for batch in pipe2:
        assert isinstance(batch, list)
        resumed.extend(batch)
        pipe2.commit()

    assert len(consumed) == 8
    assert len(resumed) == 32
    assert consumed + resumed == docs

    # Restoring a saved checkpoint clears abandoned staged dedup entries from an uncommitted break.
    docs2 = [f"item_{i:04d} unique body" for i in range(24)]
    shared_dedup = StreamDeduplicator()
    pipe_a = ResumablePipeline(
        source=docs2,
        batch_size=4,
        prefetch_batches=4,
        deduplicator=shared_dedup,
        return_string_tensor=False,
    )
    committed_rows: list[str] = []
    saved: dict | None = None
    for idx, batch in enumerate(pipe_a):
        assert isinstance(batch, list)
        if idx == 0:
            committed_rows.extend(batch)
            pipe_a.commit()
            saved = pipe_a.state_dict()
        else:
            break

    assert saved is not None
    pipe_b = ResumablePipeline(
        source=docs2,
        batch_size=4,
        prefetch_batches=4,
        deduplicator=shared_dedup,
        return_string_tensor=False,
    )
    pipe_b.load_state_dict(saved)
    rest: list[str] = []
    for batch in pipe_b:
        assert isinstance(batch, list)
        rest.extend(batch)
        pipe_b.commit()

    assert committed_rows + rest == docs2


def test_in_backward_no_ref_cycle_o1_auto_exec_and_step_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import luminamoon.optimizer.in_backward as ib_mod

    # 1. Deterministic hook cleanup when optimizer leaves scope without manual gc.collect().
    model = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16))
    params = list(model.parameters())

    def _run_scoped_phase() -> None:
        scoped_opt = LuminaV(params, lr=1e-2, buffer="t2", execution="eager")
        scoped_opt.attach_in_backward(clear_grad=True)
        model(torch.randn(4, 16)).pow(2).mean().backward()

    _run_scoped_phase()
    assert all(not getattr(p, "_post_accumulate_grad_hooks", None) for p in params)
    snap_after_scope = [p.detach().clone() for p in params]
    model(torch.randn(4, 16)).pow(2).mean().backward()
    assert all(p.grad is not None for p in params)
    for before_p, cur_p in zip(snap_after_scope, params):
        assert torch.equal(before_p, cur_p.detach())

    # 2. O(1) resolve_auto_execution during backward (0 calls in backward when cached).
    deep = nn.Sequential(*[nn.Linear(8, 8) for _ in range(10)])
    opt_auto = LuminaV(deep.parameters(), lr=1e-3, buffer="t2", execution="auto")
    resolve_calls = 0

    def _counting_resolve(_opt, _group):
        nonlocal resolve_calls
        resolve_calls += 1
        return "eager"

    monkeypatch.setattr(ib_mod, "resolve_auto_execution", _counting_resolve)
    with opt_auto.attach_in_backward() as ctrl:
        assert resolve_calls == 1
        deep(torch.randn(2, 8)).pow(2).mean().backward()
        assert ctrl.finish_step() == 20
        assert resolve_calls == 1

    # 3. Failed dispatch restores state["step"] rather than advancing it permanently.
    p_fail = nn.Parameter(torch.randn(8))
    opt_fail = LuminaV([p_fail], lr=1e-3, buffer="t2", execution="eager")
    monkeypatch.setattr(
        opt_fail,
        "_dispatch_cpu_batch",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected dispatch error")),
    )
    with opt_fail.attach_in_backward() as ctrl_fail:
        with pytest.raises(RuntimeError, match="injected dispatch error"):
            (p_fail * 2.0).sum().backward()
        assert opt_fail.state[p_fail]["step"] == 0
        assert ctrl_fail.stepped_in_pass == 0


def test_activations_infinity_and_compile_backward_plus_lce_label_smoothing() -> None:
    # NumPy & Python float infinity handling for ra_tanh, ra_gelu, pos_ra_gate.
    assert ra_tanh(float("inf"), b=2.5) == 2.5
    assert ra_tanh(float("-inf"), b=2.5) == -2.5
    assert math.isnan(ra_tanh(float("nan"), b=2.5))
    assert ra_gelu(float("-inf")) == 0.0
    assert pos_ra_gate(float("inf"), b=1.5) == 1.0
    assert pos_ra_gate(float("-inf"), b=1.5) == 0.0

    arr64 = np.array([np.inf, -np.inf, 0.0, np.nan], dtype=np.float64)
    y_t = ra_tanh(arr64, b=2.5)
    assert y_t[0] == 2.5 and y_t[1] == -2.5 and y_t[2] == 0.0 and np.isnan(y_t[3])
    y_g = ra_gelu(arr64)
    assert np.isposinf(y_g[0]) and y_g[1] == 0.0 and y_g[2] == 0.0 and np.isnan(y_g[3])
    y_p = pos_ra_gate(arr64, b=1.5)
    assert y_p[0] == 1.0 and y_p[1] == 0.0 and np.isnan(y_p[3])

    # Non-contiguous float32 NumPy path and float32 dtype preservation.
    arr32_nc = np.array([np.inf, 0.0, -np.inf, 0.0], dtype=np.float32)[::2]
    y_nc = ra_tanh(arr32_nc, b=2.5)
    assert y_nc.dtype == np.float32 and np.allclose(y_nc, [2.5, -2.5])
    arr32 = np.array([-np.inf, -1.0, 0.0, 1.0, np.inf], dtype=np.float32)
    assert pos_ra_gate(arr32, b=1.0).dtype == np.float32
    assert ra_gelu(arr32).dtype == np.float32

    # Large-b torch ra_tanh must not prematurely saturate at |x| > 1e18 when |x| << b.
    x_large_b = torch.tensor([2.0e18], dtype=torch.float32)
    y_large_b = ra_tanh(x_large_b, b=1.0e20)
    assert torch.isclose(y_large_b, torch.tensor([2.0e18]), rtol=1e-2)

    # torch.compile backward on extreme finite and +/-inf stays finite (0.0 grad).
    if hasattr(torch, "compile"):
        compiled_tanh = torch.compile(lambda t: ra_tanh(t, b=2.0), backend="aot_eager")
        x_ext = torch.tensor([float("inf"), float("-inf"), 3.4e38, 1.0], dtype=torch.float32, requires_grad=True)
        compiled_tanh(x_ext).sum().backward()
        assert x_ext.grad is not None and torch.isfinite(x_ext.grad).all()
        assert x_ext.grad[0].item() == 0.0
        assert x_ext.grad[1].item() == 0.0
        assert x_ext.grad[2].item() == 0.0

    # LinearCrossEntropy with label_smoothing > 0 on large finite logits avoids -inf/NaN.
    lce = LinearCrossEntropy(in_features=4, vocab_size=128, bias=False, label_smoothing=0.1)
    with torch.no_grad():
        lce.weight.fill_(1.0)
    x_big = torch.full((2, 4), 2.0e36, dtype=torch.float32)
    target = torch.tensor([0, 1], dtype=torch.long)
    loss_fused = lce(x_big, target)
    loss_ref = F.cross_entropy(x_big @ lce.weight.t(), target, label_smoothing=0.1)
    assert torch.isfinite(loss_fused)
    assert torch.isclose(loss_fused, loss_ref, rtol=1e-4, atol=1e-4)


def test_fallback_serialization_nested_nan_and_mixed_binary_column() -> None:
    raw = serialize_table_to_bytes(
        {"meta": [{"score": float("nan"), "vals": [1.0, float("inf"), float("-inf")]}]},
        format="jsonl",
    )
    parsed = json.loads(raw.decode("utf-8").strip())
    assert parsed == {"meta": {"score": None, "vals": [1.0, None, None]}}

    pytest.importorskip("pyarrow")
    with pytest.raises(TypeError, match="mixes binary data"):
        serialize_table_to_bytes({"blob": [b"abc", "not_bytes"]}, format="parquet", hf_image_struct=False)


def test_public_dir_parity_cli_help_and_wheel_scrubber_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert dir(luminamoon.nn) == sorted(luminamoon.nn.__all__)
    assert dir(luminamoon.data) == sorted(luminamoon.data.__all__)

    help_text = luminamoon.help(topic="all", print_out=False, include_hardware=False)
    assert "attach_in_backward" in help_text
    assert "CausalMemoryTap" in help_text
    assert "FusedLinearCrossEntropy" in help_text
    assert "FusedLinearCE" not in help_text

    tools_dir = Path(__file__).resolve().parents[1] / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import build_wheel

    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    bad_whl = tmp_path / "luminamoon-2.0.0rc2-cp310-abi3-win_amd64.whl"
    bad_whl.write_bytes(b"not-a-valid-zip-archive")
    with pytest.raises(RuntimeError, match="Failed to sanitize wheel metadata"):
        build_wheel._sanitize_wheel_privacy(bad_whl, tmp_path)
    assert not bad_whl.exists()


def test_experimental_l1_load_state_dict_preserves_quantized_dtypes_and_sanitizes_nan() -> None:
    import io
    from luminamoon.experimental.optimizer import LuminaVL1Experimental

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for mode in ("fp8_packed16", "mix_fp8_fp4", "fp4_packed8"):
        torch.manual_seed(17)
        p = torch.nn.Parameter(torch.randn(17, 31, device=device, dtype=torch.bfloat16))
        opt = LuminaVL1Experimental([p], lr=1e-3, state_mode=mode, stochastic_rounding=False, warn=False)
        p.grad = torch.randn_like(p) * 0.05
        opt.step()

        orig_dtypes = {k: v.dtype for k, v in opt.state[p].items() if isinstance(v, torch.Tensor)}
        buf = io.BytesIO()
        torch.save(opt.state_dict(), buf)
        buf.seek(0)
        sd_loaded = torch.load(buf, weights_only=True)

        p2 = torch.nn.Parameter(p.detach().clone())
        opt2 = LuminaVL1Experimental([p2], lr=1e-3, state_mode=mode, stochastic_rounding=False, warn=False)
        opt2.load_state_dict(sd_loaded)
        loaded_dtypes = {k: v.dtype for k, v in opt2.state[p2].items() if isinstance(v, torch.Tensor)}
        assert loaded_dtypes == orig_dtypes, f"{mode} state dtypes mutated: {orig_dtypes} -> {loaded_dtypes}"

        g_next = torch.randn_like(p) * 0.05
        p.grad = g_next.clone()
        p2.grad = g_next.clone()
        opt.step()
        opt2.step()
        assert torch.equal(p, p2), f"{mode} resumed trajectory diverged after load_state_dict()"

        # Injected NaN / +/-Inf gradients must not poison parameters.
        p_nan = torch.nn.Parameter(torch.randn(17, 31, device=device, dtype=torch.bfloat16))
        opt_nan = LuminaVL1Experimental([p_nan], lr=1e-3, state_mode=mode, warn=False)
        p_nan.grad = torch.randn_like(p_nan) * 0.05
        p_nan.grad[0, 0] = float("nan")
        p_nan.grad[1, 0] = float("inf")
        p_nan.grad[2, 0] = float("-inf")
        opt_nan.step()
        assert torch.isfinite(p_nan).all(), f"{mode} failed to sanitize NaN/Inf gradients"


def test_luminav_cudagraph_capture_and_replay() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CUDAGraph capture test")
    from luminamoon.optimizer import LuminaV

    for fuse in (False, True):
        torch.manual_seed(23)
        p1 = torch.nn.Parameter(torch.randn(128, 128, device="cuda", dtype=torch.bfloat16))
        p2 = torch.nn.Parameter(torch.randn(128, device="cuda", dtype=torch.bfloat16))
        opt = LuminaV([p1, p2], lr=1e-3, buffer="t2", fuse_tensors=fuse)
        for _ in range(2):
            p1.grad = torch.randn_like(p1) * 0.05
            p2.grad = torch.randn_like(p2) * 0.05
            opt.step()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        p1.grad = torch.randn_like(p1) * 0.05
        p2.grad = torch.randn_like(p2) * 0.05
        with torch.cuda.graph(g):
            opt.step()
        before = p1.detach().clone()
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(p1).all() and not torch.equal(before, p1)
