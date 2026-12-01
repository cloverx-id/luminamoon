"""Regression tests covering RC1 safety and stability fixes across Rust FFI, optimizer, nn, data, and tools."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from luminamoon.optimizer import LuminaV, attach_in_backward
from luminamoon.optimizer.backends.fsdp import radial_scale_scalar
from luminamoon.optimizer.backends.numpy_backend import _radial_scale as _numpy_radial_scale
from luminamoon.optimizer.backends.probe import resolve_cpu_backend_label
from luminamoon.optimizer.standalone import StandaloneOptimizer


def _get_rs_ext():
    try:
        from luminamoon.optimizer import _luminamoon_optimizer_rs as rs_ext

        return rs_ext
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# 1. Rust FFI, Core Math & SIMD Safety
# ---------------------------------------------------------------------------


def test_ffi_rejects_readonly_numpy_and_fake_non_cpu_device():
    rs_ext = _get_rs_ext()
    if rs_ext is None:
        pytest.skip("Native Rust extension unavailable")

    ro_p = np.ones(16, dtype=np.float32)
    ro_p.flags.writeable = False
    g = np.ones(16, dtype=np.float32)
    m = np.zeros(16, dtype=np.float32)
    v = np.zeros(16, dtype=np.float32)
    sc = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    cfg = {
        "lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.0,
        "tau": 0.8, "lam": 0.3, "cautious": False, "cautious_clamp_min": 0.5,
        "buffer": 2, "stochastic_rounding": False, "bound": False, "bound_type": "coordinate",
        "bound_ratio": 0.05, "bound_floor": 0.01, "master_weights": "none", "execution": "simd",
        "fused_single_pass": True, "ema_decay": 0.95, "seed": 1337,
        "cautious_weight_decay": False, "variance_type": "standard", "variance_temper": 3.0,
        "momentum_type": "standard",
    }
    with pytest.raises((ValueError, RuntimeError)):
        rs_ext.step_pyo3([ro_p], [g], [m], [v], [None], [sc], [1], [0], cfg)

    class _FakeCudaArray:
        device = "cuda:0"
        __cuda_array_interface__ = {"shape": (16,), "typestr": "<f4", "data": (0, False), "version": 3}

    with pytest.raises((ValueError, RuntimeError, TypeError)):
        rs_ext.ra_tanh_f32_pyo3(_FakeCudaArray(), np.empty(16, dtype=np.float32), 1.0)


def test_ffi_validates_ra_scalars_and_empty_cols_stats():
    rs_ext = _get_rs_ext()
    if rs_ext is None:
        pytest.skip("Native Rust extension unavailable")

    x = np.ones((2, 4), dtype=np.float32)
    out = np.empty_like(x)
    with pytest.raises(ValueError):
        rs_ext.ra_tanh_f32_pyo3(x, out, 0.0)
    with pytest.raises(ValueError):
        rs_ext.ra_tanh_f32_pyo3(x, out, float("nan"))
    with pytest.raises(ValueError):
        rs_ext.ra_norm_f32_pyo3(x, out, None, None, -1e-6, 4)
    with pytest.raises(ValueError):
        rs_ext.ra_softmax_f32_pyo3(x, out, 2, 4, float("inf"))

    scores_empty = np.empty((3, 0), dtype=np.float32)
    probs_empty = np.empty((3, 0), dtype=np.float32)
    m_out = np.full(3, 123.0, dtype=np.float32)
    l_out = np.full(3, 123.0, dtype=np.float32)
    idx_out = np.full(3, 999, dtype=np.int64)
    rs_ext.ra_attn_weights_fwd_f32_pyo3(scores_empty, probs_empty, m_out, l_out, idx_out, 3, 0, 3, 0, False, 0.0625)
    assert np.all(np.isneginf(m_out))
    assert np.allclose(l_out, 1e-38)
    assert np.all(idx_out == 0)


def test_large_magnitude_coord_bound_and_rpm_stay_finite_across_backends():
    for exec_mode in ("simd", "scalar", "eager"):
        p = torch.full((32,), 1.0e20, dtype=torch.float32)
        p.grad = torch.full((32,), 1.0e17, dtype=torch.float32)
        opt = LuminaV(
            [p], lr=1e-3, buffer=2, bound=True, bound_type="coordinate",
            momentum_type="rpm", execution=exec_mode,
        )
        opt.step()
        opt.step()
        assert torch.isfinite(p).all(), f"Non-finite parameter under execution={exec_mode}"

    p_np = np.full((32,), 1.0e20, dtype=np.float32)
    g_np = np.full((32,), 1.0e17, dtype=np.float32)
    opt_np = LuminaV(
        [p_np], lr=1e-3, buffer=2, bound=True, bound_type="coordinate",
        momentum_type="rpm", execution="eager",
    )
    opt_np.step(grads=[g_np])
    opt_np.step(grads=[g_np])
    assert np.isfinite(p_np).all()


def test_ra_norm_bwd_and_softmax_bwd_extreme_values_stay_finite():
    rs_ext = _get_rs_ext()
    if rs_ext is None:
        pytest.skip("Native Rust extension unavailable")

    x = np.full((2, 16), 1.0e20, dtype=np.float32)
    dy = np.full((2, 16), 1.0e20, dtype=np.float32)
    w = np.ones(16, dtype=np.float32)
    dx = np.empty_like(x)
    dw = np.empty_like(w)
    db = np.empty_like(w)
    rs_ext.ra_norm_bwd_f32_pyo3(dy, x, w, dx, dw, db, 1e-6, 16)
    assert np.isfinite(dx).all()

    scores = np.array([[1.0, -np.inf, 0.5, -np.inf]], dtype=np.float32)
    probs = np.empty_like(scores)
    rs_ext.ra_softmax_f32_pyo3(scores, probs, 1, 4, 0.0625)
    grad_out = np.array([[0.2, np.inf, -0.3, -np.inf]], dtype=np.float32)
    grad_scores = np.empty_like(scores)
    rs_ext.ra_softmax_bwd_f32_pyo3(scores, probs, grad_out, grad_scores, 1, 4, 0.0625)
    assert np.isfinite(grad_scores).all()


def test_fp16_sub_min_sr_unbiased_and_cwd_subnormal_sign():
    # Sub-minimum FP16 magnitude (2^-25) must round up to 2^-24 with p=0.5, not flush to 0.
    from luminamoon.optimizer.torch_ops import _sr_quantize
    from luminamoon.optimizer.validation import _quantize_numpy

    target_val = float(2.0 ** -25)
    n = 8192
    t_out = torch.empty(n, dtype=torch.float16)
    _sr_quantize(t_out, torch.full((n,), target_val, dtype=torch.float32), use_sr=True, seed=1337)
    mean_torch = float(t_out.float().mean().item())
    assert abs(mean_torch - target_val) / target_val < 0.08

    n_out = np.empty(n, dtype=np.float16)
    _quantize_numpy(n_out, np.full((n,), target_val, dtype=np.float32), use_sr=True, seed=1337)
    mean_np = float(n_out.astype(np.float64).mean())
    assert abs(mean_np - target_val) / target_val < 0.08
    assert np.array_equal(t_out.numpy(), n_out)

    # Exact zero must remain exact zero.
    z_out = torch.empty(64, dtype=torch.float16)
    _sr_quantize(z_out, torch.zeros(64, dtype=torch.float32), use_sr=True, seed=1337)
    assert torch.all(z_out == 0.0)

    # Triangle radial scale overflow guard.
    for fn in (radial_scale_scalar, _numpy_radial_scale):
        val_large = fn(2.0e19, True)
        assert math.isfinite(val_large) and abs(val_large - 5.0e-20) < 1e-24
        assert fn(float("inf"), True) == 0.0
        assert fn(float("nan"), True) == 1.0

    # Cautious weight decay must NOT decay opposite-sign subnormal products that underflow to -0.0.
    from luminamoon.optimizer.torch_ops import _sr_apply_step_val

    p_sub = torch.tensor([-1.0e-25], dtype=torch.float32)
    step_sub = torch.tensor([1.0e-25], dtype=torch.float32)
    _sr_apply_step_val(p_sub, step_sub, lr=0.1, weight_decay=0.5, use_sr=False, cautious_weight_decay=True)
    # Without spurious decay: -1e-25 - 1e-25 = -2e-25. With spurious decay: -0.95e-25 - 1e-25 = -1.95e-25.
    assert abs(float(p_sub.item()) - (-2.0e-25)) < 1e-28


# ---------------------------------------------------------------------------
# 2. Optimizer Python, Buckets, In-Backward, Standalone & Probe
# ---------------------------------------------------------------------------


def test_multigroup_prng_seeds_do_not_collide():
    p1 = torch.ones(256, dtype=torch.bfloat16, requires_grad=True)
    p2 = torch.ones(256, dtype=torch.bfloat16, requires_grad=True)
    p1.grad = torch.full((256,), 1e-3, dtype=torch.bfloat16)
    p2.grad = torch.full((256,), 1e-3, dtype=torch.bfloat16)
    opt = LuminaV(
        [{"params": [p1], "lr": 1e-4}, {"params": [p2], "lr": 1e-4}],
        stochastic_rounding=True,
        execution="eager",
    )
    opt.step()
    assert not torch.equal(p1, p2)


def test_buckets_dtype_change_and_aliased_storage_safety():
    p = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
    opt = LuminaV([p], lr=1e-3, fuse_tensors=True, execution="eager")
    p.data = p.data.to(torch.float16)
    p.grad = torch.ones_like(p)
    opt.step()
    assert p.dtype == torch.float16

    # Distinct nn.Parameter instances sharing storage must remain tied (skipping fusion with warning).
    shared = torch.randn(16, dtype=torch.float32)
    pa = torch.nn.Parameter(shared)
    pb = torch.nn.Parameter(shared)
    with pytest.warns(UserWarning, match="aliasing"):
        opt_alias = LuminaV([pa, pb], lr=1e-3, fuse_tensors=True, execution="eager")
    pa.grad = torch.ones_like(pa)
    pb.grad = torch.ones_like(pb)
    opt_alias.step()
    assert pa.data_ptr() == pb.data_ptr()


def test_in_backward_resets_counter_on_exception_and_standalone_deepcopy():
    p = torch.nn.Parameter(torch.ones(8, dtype=torch.float32))
    opt = LuminaV([p], lr=1e-3, execution="eager")
    ctrl = attach_in_backward(opt, warn=False)
    with pytest.raises(RuntimeError, match="abort"):
        with ctrl:
            (p * 2.0).sum().backward()
            assert ctrl.stepped_in_pass == 1
            raise RuntimeError("abort")
    assert ctrl.stepped_in_pass == 0

    arr = np.ones(8, dtype=np.float32)
    so = StandaloneOptimizer([arr], {"lr": 1e-3})
    so.state[arr] = {"step": 1, "exp_avg": np.zeros(8, dtype=np.float32)}
    snap = so.state_dict()
    so.state[arr]["exp_avg"][:] = 5.0
    assert np.all(snap["state"][0]["exp_avg"] == 0.0)

    hw = {"triton_aot_available": True, "cubecl_available": False, "gpu_dispatch_threshold": 16}
    assert resolve_cpu_backend_label("auto", 64, hw, has_rust=True, is_torch=True, aot_eligible=False) == "simd"


# ---------------------------------------------------------------------------
# 3. Neural Layers
# ---------------------------------------------------------------------------


def test_nn_infinite_compile_fallback_and_empty_memory_and_bn2d_numpy():
    from luminamoon.nn import DirectiveGate, RaBatchNorm2d, TwoTierMemory
    from luminamoon.nn.activation import _dispatch_ra_gated, _ra_gelu_torch_stable

    x_inf = torch.tensor([float("inf"), float("-inf"), 0.0, 1.5], dtype=torch.float32, requires_grad=True)
    y_gelu = _ra_gelu_torch_stable(x_inf)
    loss_gelu = torch.where(torch.isfinite(y_gelu), y_gelu, torch.zeros_like(y_gelu)).sum()
    loss_gelu.backward()
    assert torch.isfinite(x_inf.grad).all()

    g_inf = torch.tensor([float("inf"), float("-inf"), 1.0], dtype=torch.float32, requires_grad=True)
    u_inf = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, requires_grad=True)
    y_glu = _dispatch_ra_gated(g_inf, u_inf, 1.0, is_swiglu=False)
    y_glu.sum().backward()
    assert torch.isfinite(g_inf.grad).all() and torch.isfinite(u_inf.grad).all()

    # Empty directive_tokens / query must not produce NaN or crash.
    dg = DirectiveGate(dim=16)
    chunks = torch.randn(2, 4, 16)
    out_dg = dg(chunks, directive_tokens=torch.empty(2, 0, 16))
    assert out_dg.shape == chunks.shape and torch.isfinite(out_dg).all()

    mem = TwoTierMemory(dim=16, max_l1=2, max_l2=4, num_heads=2)
    l1, l2 = mem(chunks, query=torch.empty(2, 0, 16))
    assert l1.shape == (2, 2, 16) and l2.shape == (2, 0, 16)

    # RaBatchNorm2d NumPy path validates channels and keeps 1D stats for C=1.
    bn = RaBatchNorm2d(1)
    with pytest.raises(ValueError, match="channels"):
        bn(np.ones((2, 3, 4, 4), dtype=np.float32))
    out_bn = bn(np.ones((2, 1, 4, 4), dtype=np.float32))
    assert out_bn.shape == (2, 1, 4, 4)
    assert tuple(bn.running_mean.shape) == (1,)


# ---------------------------------------------------------------------------
# 4. Data Engine & Sync Tool
# ---------------------------------------------------------------------------


def test_data_engine_safety_and_concat_resume(tmp_path: Path):
    from luminamoon.data import DataPipeline, PIIMasker, StateTracker, StreamDeduplicator
    from luminamoon.data.fallbacks.tracker import StateTracker as FallbackStateTracker

    # Opening StateTracker must not create or truncate an external .dedup file.
    ckpt_path = tmp_path / "run.ckpt"
    dedup_wal = tmp_path / "run.ckpt.dedup"
    dedup = StreamDeduplicator(wal_path=str(dedup_wal))
    assert dedup.is_unique("doc-alpha", batch_id=1) is True
    assert dedup.commit(batch_id=1) == 1
    orig_wal_size = dedup_wal.stat().st_size
    assert orig_wal_size > 0
    _tracker = StateTracker(str(ckpt_path))
    assert dedup_wal.stat().st_size == orig_wal_size

    # truncate_wal rejects arbitrary non-WAL files.
    bogus = tmp_path / "not_a_wal.txt"
    bogus.write_text("important user data", encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError)):
        dedup.truncate_wal(str(bogus), 0)
    assert bogus.read_text(encoding="utf-8") == "important user data"

    # Fallback StateTracker fails closed when both slots are corrupted.
    bad_ckpt = tmp_path / "corrupt.ckpt"
    bad_ckpt.write_bytes(b"\x00" * 128)
    with pytest.raises(RuntimeError):
        FallbackStateTracker(str(bad_ckpt))

    # PIIMasker must not exhibit quadratic ReDoS on long email-like strings.
    masker = PIIMasker()
    adversarial = "a" * 5000 + "@" + "b." * 2500
    t0 = time.perf_counter()
    _ = masker.mask(adversarial)
    assert (time.perf_counter() - t0) < 0.25

    # serialize_to_jsonl preserves JSON-looking strings as str (not parsed dict/list).
    from luminamoon.data import serialize_to_jsonl

    raw_jl = serialize_to_jsonl({"text": ['{"nested": [1, 2]}'], "id": [1]})
    parsed = json.loads(raw_jl.decode("utf-8").strip())
    assert isinstance(parsed["text"], str) and parsed["text"] == '{"nested": [1, 2]}'

    # packing="concat" crash-resume across a straddling document has zero duplicates.
    class _SpaceIntTokenizer:
        eos_token_id = None
        pad_token_id = 0

        def encode(self, text: str) -> list[int]:
            return [int(tok) for tok in text.split()]

    docs = ["10 11 12 13 14", "20 21 22 23 24", "30 31 32 33 34"]

    # Full uninterrupted run with seq_len=4, batch_size=1
    full_pipe = DataPipeline(
        docs, tokenizer=_SpaceIntTokenizer(), text_key="text",
        clean=False, packing="concat", seq_len=4, batch_size=1,
    )
    full_batches = [b.input_ids.tolist() for b in full_pipe]
    assert len(full_batches) >= 3

    # Interrupted run after 2 batches (straddles inside doc 1), then resume from state_dict.
    part_pipe = DataPipeline(
        docs, tokenizer=_SpaceIntTokenizer(), text_key="text",
        clean=False, packing="concat", seq_len=4, batch_size=1,
    )
    it = iter(part_pipe)
    first_two = [next(it).input_ids.tolist(), next(it).input_ids.tolist()]
    part_pipe.commit()
    saved = part_pipe.state_dict()

    resumed_pipe = DataPipeline(
        docs, tokenizer=_SpaceIntTokenizer(), text_key="text",
        clean=False, packing="concat", seq_len=4, batch_size=1,
    )
    resumed_pipe.load_state_dict(saved)
    rest = [b.input_ids.tolist() for b in resumed_pipe]
    assert first_two + rest == full_batches


def test_sync_huggingface_config_and_pdf_path():
    import importlib.util
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    tools_dir = str(repo_root / "tools")
    sync_path = repo_root / "tools" / "sync_huggingface.py"
    added = tools_dir not in sys.path
    if added:
        sys.path.insert(0, tools_dir)
    try:
        spec = importlib.util.spec_from_file_location("_sync_hf_check", sync_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if added and tools_dir in sys.path:
            sys.path.remove(tools_dir)

    cfg = mod.build_config_json("2.0.0rc1", "2.0.0-rc.1")
    assert cfg["default_params"].get("momentum_type") == "standard"
    src = sync_path.read_text(encoding="utf-8")
    assert "eval/LSE_Methodology.pdf" in src
    assert "eval/LSO_Eval.pdf" not in src


def _gloo_fsdp_sync_worker(rank: int, world_size: int, store_path: str, out_dir: str) -> None:
    import os
    import pickle
    import sys
    import torch.distributed as dist
    from luminamoon.optimizer.config import StepOptions
    from luminamoon.optimizer.backends.triton.dispatcher import _finalize_coalesced_fsdp_ema

    # Bind Gloo to loopback on macOS runners so non-loopback interfaces do not stall handshake.
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        # 1. Multi-step asymmetric grad=None across ranks must not deadlock or corrupt the inactive rank.
        p = torch.nn.Parameter(torch.ones(32, dtype=torch.float32))
        opt = LuminaV(
            [p], lr=1e-2, buffer=2, cautious=True, bound=True, bound_type="radial",
            fused_single_pass=True, fsdp_sync=True, execution="eager", seed=1337,
        )
        # Step 1: rank 0 has grad=None, rank 1 has grad=ones
        p.grad = None if rank == 0 else torch.ones(32, dtype=torch.float32)
        opt.step()
        p_after_s1 = p.detach().clone()
        step_after_s1 = int(opt.state[p]["step"])
        # Step 2: both ranks have grad=ones (tests pass-1 vs single-pass sync consistency)
        p.grad = torch.ones(32, dtype=torch.float32)
        opt.step()
        # Step 3: rank 1 has grad=None, rank 0 has grad=ones
        p.grad = torch.ones(32, dtype=torch.float32) if rank == 0 else None
        opt.step()
        sc_after_s3 = opt.state[p]["scratch"][3:5].tolist()

        # 2. BF16 & FP16 global-offset SR invariance across 2 ranks.
        sr_out = {}
        for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
            p_s = torch.nn.Parameter(torch.full((64,), 1.0, dtype=dt))
            opt_s = LuminaV(
                [p_s], lr=1e-4, buffer=2, master_weights="none", stochastic_rounding=True,
                cautious=True, bound=True, bound_type="radial", fsdp_sync=True, execution="eager", seed=1337,
            )
            p_s.grad = torch.full((64,), 0.123456, dtype=dt)
            opt_s.step()
            sr_out[dt_name] = p_s.detach().view(torch.uint16).tolist()

        # 3. _finalize_coalesced_fsdp_ema sorts by parameter index across ranks.
        sc0 = torch.tensor([10.0, 1.0, 100.0, 1.0, 1.0, 0.0]) if rank == 0 else torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0])
        sc1 = torch.tensor([20.0, 2.0, 200.0, 1.0, 1.0, 0.0]) if rank == 0 else torch.tensor([200.0, 20.0, 2000.0, 1.0, 1.0, 0.0])
        sc2 = torch.tensor([30.0, 3.0, 300.0, 1.0, 1.0, 0.0]) if rank == 0 else torch.tensor([300.0, 30.0, 3000.0, 1.0, 1.0, 0.0])
        opts_ema = StepOptions.from_group(opt.param_groups[0], fallback_seed=1337)
        if rank == 0:
            pending = [(0, sc0, 100, False, (None,)), (1, sc1, 200, False, (None,)), (2, sc2, 300, False, (None,))]
        else:
            # Deliberately reversed/shuffled arrival order on rank 1 (as happens with multi-tensor + empty shard).
            pending = [(1, sc1, 200, False, (None,)), (2, sc2, 300, False, (None,)), (0, sc0, 0, False, (None,))]
        _finalize_coalesced_fsdp_ema(pending, opts_ema)
        ema_sc34 = [sc0[3:5].tolist(), sc1[3:5].tolist(), sc2[3:5].tolist()]

        with open(os.path.join(out_dir, f"rank_{rank}.pkl"), "wb") as fh:
            pickle.dump({
                "p_after_s1": p_after_s1.tolist(),
                "step_after_s1": step_after_s1,
                "sc_after_s3": sc_after_s3,
                "sr_out": sr_out,
                "ema_sc34": ema_sc34,
            }, fh)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_fsdp_gloo_asymmetric_none_grad_sr_offset_and_pending_ema_order(tmp_path: Path):
    import multiprocessing as mp
    import pickle
    import time

    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")

    store_path = str(tmp_path / "gloo_store")
    out_dir = str(tmp_path)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_gloo_fsdp_sync_worker, args=(r, 2, store_path, out_dir)) for r in range(2)]
    for pr in procs:
        pr.start()
    deadline = time.monotonic() + 120.0
    for pr in procs:
        pr.join(timeout=max(0.1, deadline - time.monotonic()))
    alive = [r for r, pr in enumerate(procs) if pr.is_alive()]
    for pr in procs:
        if pr.is_alive():
            pr.terminate()
            pr.join(timeout=2.0)
    assert not alive, f"FSDP Gloo workers deadlocked: {alive}"
    for r, pr in enumerate(procs):
        assert pr.exitcode == 0, f"Worker rank {r} failed with exitcode={pr.exitcode}"

    with open(tmp_path / "rank_0.pkl", "rb") as fh:
        r0 = pickle.load(fh)
    with open(tmp_path / "rank_1.pkl", "rb") as fh:
        r1 = pickle.load(fh)

    # Rank 0 had grad=None on step 1 -> weights untouched and step count stayed 0.
    assert all(v == 1.0 for v in r0["p_after_s1"])
    assert r0["step_after_s1"] == 0
    assert r1["step_after_s1"] == 1
    assert np.allclose(r0["sc_after_s3"], r1["sc_after_s3"], atol=1e-6)

    # Global-offset SR parity vs 1-rank 128-element reference.
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        p_ref = torch.nn.Parameter(torch.full((128,), 1.0, dtype=dt))
        opt_ref = LuminaV(
            [p_ref], lr=1e-4, buffer=2, master_weights="none", stochastic_rounding=True,
            cautious=True, bound=True, bound_type="radial", fsdp_sync=False, execution="eager", seed=1337,
        )
        p_ref.grad = torch.full((128,), 0.123456, dtype=dt)
        opt_ref.step()
        ref_u16 = p_ref.detach().view(torch.uint16).tolist()
        assert r0["sr_out"][dt_name] == ref_u16[:64]
        assert r1["sr_out"][dt_name] == ref_u16[64:]

    # _finalize_coalesced_fsdp_ema produces identical EMA state across ranks despite reversed arrival order.
    assert np.allclose(r0["ema_sc34"], r1["ema_sc34"], atol=1e-6)


def test_native_fp8_supported_accepts_string_device():
    from luminamoon.experimental.optimizer import native_fp8_supported

    assert native_fp8_supported(None) is False
    assert native_fp8_supported("cpu") is False
    assert native_fp8_supported(torch.device("cpu")) is False
    assert isinstance(native_fp8_supported("cuda"), bool)


def test_in_backward_warns_in_multi_rank_non_dtensor_mode(monkeypatch):
    import warnings

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args, **kwargs: 2)
    monkeypatch.delenv("LUMINAMOON_SUPPRESS_WARNINGS", raising=False)

    p = torch.nn.Parameter(torch.ones(8, dtype=torch.float32))
    opt = LuminaV([p], lr=1e-3, execution="eager", fsdp_sync=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ctrl = opt.attach_in_backward(pre_resolve_execution=False, warn=True)
    ctrl.detach()
    ddp_msgs = [str(w.message) for w in caught if "DistributedDataParallel" in str(w.message)]
    assert len(ddp_msgs) == 1

    # warn=False suppresses the DDP warning.
    with warnings.catch_warnings(record=True) as caught_quiet:
        warnings.simplefilter("always")
        ctrl_quiet = opt.attach_in_backward(pre_resolve_execution=False, warn=False)
    ctrl_quiet.detach()
    assert not any("DistributedDataParallel" in str(w.message) for w in caught_quiet)

    # fsdp_sync=True does not trigger the non-FSDP multi-rank warning.
    opt_fsdp = LuminaV([p], lr=1e-3, execution="eager", fsdp_sync=True)
    with warnings.catch_warnings(record=True) as caught_fsdp:
        warnings.simplefilter("always")
        ctrl_fsdp = opt_fsdp.attach_in_backward(pre_resolve_execution=False, warn=True)
    ctrl_fsdp.detach()
    assert not any("DistributedDataParallel" in str(w.message) for w in caught_fsdp)



