"""Permanent regression tests for v2.0.0 GA pre-release fixes (FFI, data, optimizer, nn, CLI, eval)."""

from __future__ import annotations

import copy
import functools
import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from luminamoon import AutoTune, LuminaV
from luminamoon.data.fallbacks.coordinate import StreamCoordinate as PyFallbackCoord
from luminamoon.data.fallbacks.dedup import StreamDeduplicator as PyFallbackDedup
from luminamoon.data.fallbacks.string_tensor import RustStringTensor as PyFallbackStringTensor
from luminamoon.data.fallbacks.tracker import StateTracker as PyFallbackTracker
from luminamoon.data.packing import SequencePacker
from luminamoon.experimental.nn.hadamard import HadamardKVCacheQuantizer
from luminamoon.experimental.optimizer.spectral import (
    LuminaVHybridSpectralExperimental,
    tiled_newton_schulz,
)
from luminamoon.experimental.optimizer.t2_l1 import LuminaVL1Experimental
from luminamoon.nn import (
    DistanceDecayBias,
    LatentKVAttention,
    OrthogonalHub,
    QRoPE,
    RaMoE,
    RaNorm,
    ReversibleDKDBlock,
    SlotCrossAttention,
    pos_ra_gate,
    ra_softmax,
    ra_swiglu,
)


def test_ffi_rejects_duck_typed_fake_tensor() -> None:
    from luminamoon.optimizer import luminav as lum_mod

    rs = getattr(lum_mod, "_luminamoon_rs", None)
    if rs is None:
        pytest.skip("Native Rust extension unavailable")

    class FakeTensor:
        dtype = torch.float32
        device = torch.device("cpu")

        def is_contiguous(self) -> bool:
            return True

        def element_size(self) -> int:
            return 4

        def numel(self) -> int:
            return 4

        def data_ptr(self) -> int:
            return 0x1000

    out = torch.zeros(4, dtype=torch.float32)
    with pytest.raises(ValueError, match="concrete torch.Tensor or numpy.ndarray"):
        rs.ra_tanh_f32_pyo3(FakeTensor(), out, 1.0)


def test_cubecl_ffi_validates_positive_finite_scalars() -> None:
    from luminamoon.optimizer import luminav as lum_mod

    rs = getattr(lum_mod, "_luminamoon_rs", None)
    if rs is None or not hasattr(rs, "ra_norm_cubecl_f32_pyo3"):
        pytest.skip("Native Rust extension unavailable")

    x = torch.ones(4, dtype=torch.float32)
    y = torch.zeros(4, dtype=torch.float32)
    with pytest.raises(ValueError, match="strictly positive"):
        rs.ra_norm_cubecl_f32_pyo3(x, y, None, None, -1.0, 4)
    with pytest.raises(ValueError, match="strictly positive"):
        rs.ra_tanh_cubecl_f32_pyo3(x, y, float("nan"))
    with pytest.raises(ValueError, match="strictly positive"):
        rs.ra_softmax_cubecl_f32_pyo3(x, y, 4, -0.5)


def test_fallback_data_parity_and_continue_lane_validation(tmp_path: Path) -> None:
    st = PyFallbackStringTensor(["a", "b", "c"])
    assert st.get(-1) == "c"
    assert st.get(-3) == "a"
    assert st.get(-4) is None

    wal_path = tmp_path / "dedup.wal"
    d1 = PyFallbackDedup()
    assert d1.is_unique("doc-1", batch_id=1)
    d1.commit(batch_id=1)
    d1.save_wal(str(wal_path))

    d2 = PyFallbackDedup()
    assert d2.is_unique("doc-1", batch_id=2)
    d2.load_wal(str(wal_path))
    assert len(d2) == 1

    meta_path = tmp_path / "meta.bin"
    tr = PyFallbackTracker(str(meta_path))
    tr._dedup_count = 100
    tr.stage_batch(1, PyFallbackCoord())
    tr.commit_up_to(1)
    raw_128 = meta_path.read_bytes()[:128]
    meta_path.write_bytes(raw_128)
    with pytest.raises(RuntimeError, match="Corrupted metadata checkpoint"):
        PyFallbackTracker(str(meta_path))

    packer = SequencePacker(batch_size=1, seq_len=8, mode="continue", cont_token_id=99)
    with pytest.raises(ValueError, match="Invalid continue-lane state"):
        packer.load_state(
            {
                "mode": "continue",
                "continue_sched": {
                    "pending": [],
                    "lanes": [
                        {
                            "seg": {"tokens": [1, 2, 3, 4], "source_name": "s", "row_idx": 0, "pos_offset": 0},
                            "offset": 0,
                            "chunk_index": 1,
                        }
                    ],
                },
            }
        )


def test_ra_softmax_bwd_ignores_inf_grad_on_inactive_slots() -> None:
    s = torch.tensor([[10.0, 9.0, -30.0, -40.0]], dtype=torch.float32, requires_grad=True)
    p = ra_softmax(s, dim=-1)
    grad_out = torch.tensor([[1.0, -1.0, float("inf"), float("nan")]], dtype=torch.float32)
    p.backward(grad_out)
    assert s.grad is not None
    assert torch.isfinite(s.grad).all()
    assert s.grad[0, 2].item() == 0.0
    assert s.grad[0, 3].item() == 0.0


def test_ranorm_1e38_and_pos_ra_gate_inf_stability() -> None:
    norm = RaNorm(16)
    x = torch.full((2, 16), 1e38, dtype=torch.bfloat16, requires_grad=True)
    y = norm(x)
    assert torch.isfinite(y).all()
    assert torch.allclose(y.float(), torch.ones_like(y.float()), atol=1e-2)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    z = torch.tensor([float("-inf"), float("inf")], dtype=torch.float32, requires_grad=True)
    pos_ra_gate(z).sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

    g_nc = np.array([[float("-inf"), 1.0], [2.0, -3.0]], dtype=np.float32)[:, ::1].T
    u_nc = np.ones_like(g_nc)
    out = ra_swiglu(g_nc, u_nc)
    assert np.isfinite(out).all()


def test_luminav_empty_group_step_rollback_eager_noncontig_and_numpy_sd() -> None:
    opt_empty = LuminaV([{"params": []}])
    p = nn.Parameter(torch.randn(8))
    opt_empty.add_param_group({"params": [p]})
    assert opt_empty._is_torch_mode is True

    p_err = nn.Parameter(torch.randn(8))
    opt_err = LuminaV([p_err], lr=1e-2)
    p_err.grad = torch.ones(8)
    opt_err.step()
    assert opt_err.state[p_err]["step"] == 1
    with pytest.raises((ValueError, RuntimeError)):
        opt_err.step(grads=[torch.ones(12)])
    assert opt_err.state[p_err]["step"] == 1

    p_nc = nn.Parameter(torch.randn(4, 6)[:, ::2])
    assert not p_nc.is_contiguous()
    opt_nc = LuminaV([p_nc], lr=1e-2, execution="eager")
    p_nc.grad = torch.ones_like(p_nc)
    opt_nc.step()
    assert opt_nc.state[p_nc]["step"] == 1

    arr = np.ones(8, dtype=np.float32)
    with pytest.raises(ValueError, match="more than one parameter group"):
        LuminaV([{"params": [arr]}, {"params": [arr]}])

    arr16 = np.ones(8, dtype=np.float16)
    opt_none = LuminaV([arr16], lr=1e-2, master_weights="none")
    opt_none.step(grads=[np.ones(8, dtype=np.float16)])
    sd = opt_none.state_dict()
    sd["param_groups"][0]["master_weights"] = "full"
    arr16_b = np.ones(8, dtype=np.float16)
    opt_full = LuminaV([arr16_b], lr=1e-2, master_weights="full")
    opt_full.load_state_dict(sd)
    assert opt_full.state[arr16_b]["exp_avg"].dtype == np.float32


def test_autotune_grad_dtype_search_space_partial_and_empty_data() -> None:
    m = nn.Linear(4, 4, dtype=torch.bfloat16)
    m.weight.grad_dtype = torch.float32
    m.weight.grad = torch.ones_like(m.weight, dtype=torch.float32)
    x = torch.randn(4, 4, dtype=torch.bfloat16)
    y = torch.randn(4, 4, dtype=torch.bfloat16)
    loss_fn = lambda mod: (mod(x) - y).pow(2).mean()

    AutoTune(m, loss_fn=loss_fn, lr_steps=2, lr_multipliers=(1.0,), tune_hardware=False, verbose=False)
    assert m.weight.grad is not None and m.weight.grad.dtype == torch.float32

    m2 = nn.Linear(4, 4)
    x2, y2 = torch.randn(4, 4), torch.randn(4, 4)
    with pytest.raises(ValueError, match="yielded zero batches"):
        AutoTune(
            m2,
            loss_fn=lambda mod, b: (mod(b[0]) - b[1]).pow(2).mean(),
            data=[],
            lr_steps=2,
            lr_multipliers=(1.0,),
            tune_hardware=False,
            verbose=False,
        )

    tune_p = AutoTune(
        m2,
        loss_fn=lambda mod: (mod(x2) - y2).pow(2).mean(),
        optimizer_cls=functools.partial(LuminaV, cautious=False),
        lr_steps=2,
        lr_multipliers=(1.0,),
        tune_hardware=False,
        verbose=False,
    )
    assert "lr" in tune_p.config


def test_nn_deepcopy_pickle_slot_ctx0_and_reversible_ramoe_parity() -> None:
    for mod in (
        QRoPE(head_dim=16, max_seq_len=32),
        DistanceDecayBias(num_heads=4),
        LatentKVAttention(dim=32, num_heads=4, max_seq_len=32),
        OrthogonalHub(hub_size=8, dim=16),
    ):
        cloned = copy.deepcopy(mod)
        restored = pickle.loads(pickle.dumps(mod))
        assert type(cloned) is type(mod)
        assert type(restored) is type(mod)

    slot = SlotCrossAttention(dim=16, num_heads=4, num_terminals=2, slots_per_terminal=2)
    tb = torch.randn(2, 2, 16, requires_grad=True)
    ctx = torch.randn(2, 0, 16, requires_grad=True)
    out = slot(tb, ctx)
    out.sum().backward()
    assert tb.grad is not None and ctx.grad is not None

    torch.manual_seed(0)
    b_rev = ReversibleDKDBlock(
        dim=64,
        num_heads=4,
        reversible=True,
        drift_ffn=RaMoE(32, 64, num_experts=4, top_k=2, loss_free_balance=True, bias_update_speed=0.25),
    )
    b_std = copy.deepcopy(b_rev)
    b_std.reversible = False
    q0 = torch.randn(2, 4, 32, requires_grad=True)
    p0 = torch.randn(2, 4, 32, requires_grad=True)
    q1 = q0.detach().clone().requires_grad_(True)
    p1 = p0.detach().clone().requires_grad_(True)
    qr, pr, _ = b_rev(q0, p0)
    qs, ps, _ = b_std(q1, p1)
    (qr.sum() + pr.sum()).backward()
    (qs.sum() + ps.sum()).backward()
    assert q0.grad is not None and q1.grad is not None
    assert (q0.grad - q1.grad).abs().max().item() < 1e-4
    assert (b_rev.drift_ffn.expert_bias - b_std.drift_ffn.expert_bias).abs().max().item() < 1e-6


def test_experimental_0numel_spectral_reload_and_veval_nan_guards() -> None:
    p0 = nn.Parameter(torch.empty(0, 4, dtype=torch.float32))
    p0.grad = torch.empty(0, 4, dtype=torch.float32)
    opt_l1 = LuminaVL1Experimental([p0], state_mode="factored2d", warn=False)
    opt_l1.step()

    q = HadamardKVCacheQuantizer(block_size=16, warn=False)
    qi, sc = q.quantize(torch.empty(2, 0, 16))
    dq = q.dequantize(qi, sc)
    assert dq.shape == (2, 0, 16)

    p16 = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    p16.grad = torch.full((4, 4), 5e-8, dtype=torch.bfloat16)
    opt_sp = LuminaVHybridSpectralExperimental([p16], eps=1e-8, warn=False)
    opt_sp.step()
    sd = opt_sp.state_dict()
    opt_sp2 = LuminaVHybridSpectralExperimental([p16], eps=1e-8, warn=False)
    opt_sp2.load_state_dict(sd)
    assert opt_sp2.state[p16]["m"].dtype == torch.float32
    assert tiled_newton_schulz(torch.full((4, 4), 5e-8)).abs().max().item() > 0.0

    import importlib.util

    stats_path = Path(__file__).resolve().parents[1] / "eval" / "modules" / "v_eval_stats.py"
    spec = importlib.util.spec_from_file_location("_v_eval_stats_standalone", stats_path)
    assert spec is not None and spec.loader is not None
    v_eval_stats = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = v_eval_stats
    spec.loader.exec_module(v_eval_stats)
    VEvalRunMetrics = v_eval_stats.VEvalRunMetrics
    compute_paired_ci = v_eval_stats.compute_paired_ci
    evaluate_veval_multiseed_verdict = v_eval_stats.evaluate_veval_multiseed_verdict

    ci = compute_paired_ci([0.5, float("nan"), 0.5])
    assert math.isnan(ci.min_delta) and math.isnan(ci.max_delta)

    good = [
        VEvalRunMetrics(
            contender="LuminaV_Buffer2_Dual",
            task_code="P8.1",
            val_loss=1.0,
            vram_opt_gb=0.1,
            opt_step_ms=1.0,
            top1_acc=80.0,
            passed_f1_f2=True,
        )
        for _ in range(5)
    ]
    bad = list(good)
    bad[0] = VEvalRunMetrics(
        contender="LuminaV_Buffer2_Dual",
        task_code="P8.1",
        val_loss=1.0,
        vram_opt_gb=float("nan"),
        opt_step_ms=float("nan"),
        top1_acc=80.0,
        passed_f1_f2=True,
    )
    verdict = evaluate_veval_multiseed_verdict(bad, good)
    assert verdict.passed is False


def test_cli_ascii_and_flag_precedence_and_root_lazy_getattr() -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "ascii"
    env["PYTHONUTF8"] = "0"
    r_help = subprocess.run(
        [sys.executable, "-B", "-m", "luminamoon", "--help", "--no-hardware"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r_help.returncode == 0

    with tempfile.TemporaryDirectory() as td:
        out_f = Path(td) / "ver.txt"
        r_ver = subprocess.run(
            [sys.executable, "-B", "-m", "luminamoon", "--version", f"--output={out_f}", "--quiet"],
            capture_output=True,
            text=True,
        )
        assert r_ver.returncode == 0
        assert out_f.read_text(encoding="utf-8").strip().startswith("luminamoon ")

    r_conflict = subprocess.run(
        [sys.executable, "-B", "-m", "luminamoon", "--topic=hardware", "--no-hardware"],
        capture_output=True,
        text=True,
    )
    assert r_conflict.returncode == 2

    r_lazy = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, luminamoon as lm; assert not hasattr(lm, 'nonexistent_xyz_123'); "
            "assert 'torch' not in sys.modules and 'numpy' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert r_lazy.returncode == 0


def test_fsdp2_analytic_dtensor_offset_and_in_backward_zero_collectives(monkeypatch):
    """P0 live-2xT4 regression: DTensor shard offsets must be local (0 collectives) and
    in_backward must never invoke NCCL collectives inside post-accumulate grad hooks."""
    import torch
    from luminamoon import LuminaV
    from luminamoon.optimizer.backends.fsdp import (
        _dtensor_shard_element_offset,
        prepare_fsdp_local_views,
    )

    class _FakeShard:
        def __init__(self, dim: int):
            self.dim = dim

    class _FakeReplicate:
        pass

    class _FakeMesh:
        def __init__(self, sizes, ranks):
            self._sizes = sizes
            self._ranks = ranks

        def size(self, dim: int) -> int:
            return self._sizes[dim]

        def get_local_rank(self, dim: int) -> int:
            return self._ranks[dim]

        def get_group(self, dim: int):
            return f"pg_{dim}"

    class _FakeDTensor:
        def __init__(self, shape, sizes, ranks, placements, local_t):
            self.shape = shape
            self.device_mesh = _FakeMesh(sizes, ranks)
            self.placements = placements
            self._local = local_t

        def to_local(self):
            return self._local

    # 1D uneven shard (7, 6) across ws=2 -> rank 0 has 4*6=24 (offset 0), rank 1 has 3*6=18 (offset 24)
    p0 = _FakeDTensor((7, 6), (2,), (0,), (_FakeShard(0),), torch.zeros(4, 6))
    p1 = _FakeDTensor((7, 6), (2,), (1,), (_FakeShard(0),), torch.zeros(3, 6))
    assert _dtensor_shard_element_offset(p0) == 0
    assert _dtensor_shard_element_offset(p1) == 24

    # HSDP 2D mesh (replicate=2, shard=2) on (7, 6)
    h1 = _FakeDTensor((7, 6), (2, 2), (1, 1), (_FakeReplicate(), _FakeShard(0)), torch.zeros(3, 6))
    assert _dtensor_shard_element_offset(h1) == 24

    # Negative shard dim normalization: Shard(-1) must match Shard(ndim - 1)
    n2_pos = _FakeDTensor((4, 6), (2,), (1,), (_FakeShard(1),), torch.zeros(4, 3))
    n2_neg = _FakeDTensor((4, 6), (2,), (1,), (_FakeShard(-1),), torch.zeros(4, 3))
    assert _dtensor_shard_element_offset(n2_neg) == _dtensor_shard_element_offset(n2_pos) == 12
    n3_pos = _FakeDTensor((2, 3, 8), (2,), (1,), (_FakeShard(2),), torch.zeros(2, 3, 4))
    n3_neg = _FakeDTensor((2, 3, 8), (2,), (1,), (_FakeShard(-1),), torch.zeros(2, 3, 4))
    assert _dtensor_shard_element_offset(n3_neg) == _dtensor_shard_element_offset(n3_pos) == 24

    # Fail loudly if any collective is called during prepare_fsdp_local_views on DTensor or in_backward
    def _forbid(*_args, **_kwargs):
        raise AssertionError("Unexpected torch.distributed collective invoked!")

    monkeypatch.setattr(torch.distributed, "all_gather", _forbid)
    monkeypatch.setattr(torch.distributed, "all_reduce", _forbid)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *_a, **_kw: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *_a, **_kw: 0)

    _, _, _, _, _, _, offs = prepare_fsdp_local_views(
        [p1], [None], [p1._local], [], None, fsdp_sync=True, use_sr=True, allow_collectives=True  # type: ignore[list-item]
    )
    assert offs == [24]

    # Verify attach_in_backward with fsdp_sync=True + cautious=True + bound=True executes 0 collectives
    w = torch.nn.Parameter(torch.randn(16, 16))
    opt = LuminaV([w], lr=1e-3, buffer="t2", fsdp_sync=True, cautious=True, bound=True, stochastic_rounding=True)
    ctrl = opt.attach_in_backward(pre_resolve_execution=False, warn=False)
    try:
        (w * w).sum().backward()
        ctrl.finish_step()
    finally:
        ctrl.detach()
    assert torch.isfinite(w).all()


def test_ranorm_1d_eager_backward_all_dtypes() -> None:
    """1D RaNorm backward on eager fallback must preserve (D,) weight/bias gradient shapes."""
    for dtype in (torch.bfloat16, torch.float16, torch.float64):
        for use_bias in (False, True):
            layer = RaNorm(8, bias=use_bias).to(dtype)
            x = torch.randn(8, dtype=dtype, requires_grad=True)
            y = layer(x)
            y.sum().backward()
            assert x.grad is not None and x.grad.shape == (8,) and torch.isfinite(x.grad).all()
            assert layer.weight is not None and layer.weight.grad is not None and layer.weight.grad.shape == (8,)
            if use_bias:
                assert layer.bias is not None and layer.bias.grad is not None and layer.bias.grad.shape == (8,)
