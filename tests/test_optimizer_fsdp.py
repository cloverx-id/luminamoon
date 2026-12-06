from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    if any((ROOT_PYTHON / "luminamoon" / "optimizer").glob("_luminamoon_optimizer_rs*")):
        sys.path.insert(0, str(ROOT_PYTHON))
    else:
        sys.path.append(str(ROOT_PYTHON))

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from luminamoon.optimizer import LuminaV
from luminamoon.optimizer.backends.fsdp import (
    fallback_post_step_ema,
    sync_empty_fsdp_shard,
    sync_fsdp_scratch_batch,
)
from luminamoon.optimizer.config import StepOptions


def _configure_gloo_env() -> None:
    # Bind Gloo to lo0 on macOS to prevent mDNS/interface lookup stalls in spawned ranks.
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")


def _make_step_opts(
    *,
    buffer: Any = 2,
    bound_type: str = "radial",
    cautious: bool = True,
    fused_single_pass: bool = True,
    ema_decay: float = 0.80,
    fsdp_sync: bool = True,
    lr: float = 1e-2,
    bound_ratio: float = 0.05,
) -> StepOptions:
    return StepOptions(
        lr=lr,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        cautious_weight_decay=False,
        variance_type="standard",
        variance_temper=3.0,
        momentum_type="standard",
        tau=0.8,
        lam=0.3,
        cautious=cautious,
        clamp_min=0.5,
        buffer=buffer,
        use_sr=False,
        bound=True,
        bound_type=bound_type,  # type: ignore[arg-type]
        bound_ratio=bound_ratio,
        bound_floor=1e-2,
        master_weights="none",
        execution="eager",
        fused_single_pass=fused_single_pass,
        ema_decay=ema_decay,
        fsdp_sync=fsdp_sync,
        seed=1337,
    )


def _fsdp_parity_batch_worker(
    rank: int,
    world_size: int,
    store_path: str,
    out_dir: str,
    cases: List[Tuple[Any, bool]],
    full_params_data: List[torch.Tensor],
    step_grads_data: List[List[torch.Tensor]],
) -> None:
    _configure_gloo_env()
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        results: List[Dict[str, Any]] = []
        for buffer_mode, fused_single_pass in cases:
            sharded_params: List[torch.Tensor] = []
            split_slices: List[Tuple[int, int]] = []
            for full_p in full_params_data:
                n = full_p.numel()
                half = n // world_size
                start = rank * half
                end = n if rank == world_size - 1 else (rank + 1) * half
                split_slices.append((start, end))
                sharded_params.append(full_p[start:end].clone().detach())

            opt = LuminaV(
                sharded_params,
                lr=1e-2,
                weight_decay=0.05,
                buffer=buffer_mode,
                cautious=True,
                bound=True,
                bound_type="radial",
                bound_ratio=0.05,
                stochastic_rounding=False,
                fused_single_pass=fused_single_pass,
                fsdp_sync=True,
                execution="eager",
                prewarm_jit=False,
                seed=1337,
            )
            assert opt.param_groups[0]["fsdp_sync"] is True

            for grads_for_step in step_grads_data:
                for p, full_g, (start, end) in zip(sharded_params, grads_for_step, split_slices):
                    p.grad = full_g[start:end].clone()
                opt.step()

            scratches = [opt.state[p]["scratch"].clone() for p in sharded_params]
            results.append(
                {
                    "params": [p.detach().clone() for p in sharded_params],
                    "scratches": scratches,
                }
            )
        torch.save({"results": results}, Path(out_dir) / f"rank_{rank}.pt")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _fsdp_empty_shard_batch_worker(
    rank: int,
    world_size: int,
    store_path: str,
    out_dir: str,
    cases: List[Tuple[int, bool]],
) -> None:
    _configure_gloo_env()
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        results: List[List[torch.Tensor]] = []
        for num_params, fused_single_pass in cases:
            gen = torch.Generator().manual_seed(2026)
            params: List[torch.Tensor] = []
            grads_per_step: List[List[torch.Tensor]] = [[], [], []]
            for _ in range(num_params):
                full_p = torch.randn(64, generator=gen, dtype=torch.float32)
                full_g_steps = [torch.randn(64, generator=gen, dtype=torch.float32) for _ in range(3)]
                if rank == 0:
                    p = full_p.clone().detach()
                    for s_idx in range(3):
                        grads_per_step[s_idx].append(full_g_steps[s_idx].clone())
                else:
                    # Simulate an empty FSDP shard on rank 1
                    p = torch.empty((0,), dtype=torch.float32)
                    for s_idx in range(3):
                        grads_per_step[s_idx].append(torch.empty((0,), dtype=torch.float32))
                params.append(p)

            opt = LuminaV(
                params,
                lr=1e-2,
                weight_decay=0.02,
                buffer="t2",
                cautious=True,
                bound=True,
                bound_type="radial",
                bound_ratio=0.05,
                stochastic_rounding=False,
                fused_single_pass=fused_single_pass,
                fsdp_sync=True,
                execution="eager",
                prewarm_jit=False,
                seed=1337,
            )
            for s_idx in range(3):
                for p, g in zip(params, grads_per_step[s_idx]):
                    p.grad = g
                opt.step()

            results.append([opt.state[p]["scratch"].clone() for p in params])
        torch.save({"results": results}, Path(out_dir) / f"empty_rank_{rank}.pt")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_fsdp_sync_disabled_when_distributed_uninitialized(caplog: pytest.LogCaptureFixture) -> None:
    p = torch.randn(32, dtype=torch.float32)
    with caplog.at_level("WARNING", logger="LuminaV"):
        opt = LuminaV([p], fsdp_sync=True, prewarm_jit=False)
    assert opt.param_groups[0]["fsdp_sync"] is False
    assert any("fsdp_sync=True" in rec.message for rec in caplog.records)


def test_fsdp_scratch_batch_coalesces_to_single_all_reduce(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[Tuple[Tuple[int, ...], Any]] = []

    def fake_all_reduce(buf: torch.Tensor, op: Any = None) -> None:
        calls.append((tuple(buf.shape), op))
        # Simulate summing two identical ranks
        buf.mul_(2.0)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    sc0 = torch.tensor([10.0, 2.5, 4.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    sc1 = torch.tensor([5.0, 1.0, 9.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    totals = sync_fsdp_scratch_batch([sc0, sc1], [20, 10])

    assert len(calls) == 1
    assert calls[0][0] == (2, 4)
    assert totals == [40.0, 20.0]
    assert torch.allclose(sc0[:3], torch.tensor([20.0, 5.0, 8.0]))
    assert torch.allclose(sc1[:3], torch.tensor([10.0, 2.0, 18.0]))
    assert sc0[3].item() == 1.0 and sc1[4].item() == 1.0


def test_fsdp_fallback_post_step_ema_fast_brake_and_empty_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Single-rank mock: add a virtual peer contribution inside all_reduce
    def fake_all_reduce(buf: torch.Tensor, op: Any = None) -> None:
        if buf.ndim == 1:
            buf[0] += 8.0
            buf[1] += 100.0
            buf[2] += 1.0
            buf[3] += 16.0

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    opts = _make_step_opts(buffer="t2", bound_type="radial", ema_decay=0.80, lr=0.5, bound_ratio=0.05)

    # 1. Fast-brake radial check: large u_sq_sum makes target_bound << old_bound (1.0),
    # so gamma_eff must clamp to min(0.80, 0.10) = 0.10.
    sc = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    fallback_post_step_ema(sc, 0, opts, scratch_synced=False)
    assert sc[:3].abs().max().item() == 0.0
    assert sc[5].item() == 0.0
    # m_bar = clamp(8 / 16, 0.5, 1.0) = 0.5 -> target_cautious = 2.0 -> 0.8*1 + 0.2*2 = 1.2
    assert math.isclose(sc[3].item(), 1.2, rel_tol=1e-6)
    r = (opts.lr * (math.sqrt(100.0) * 1.2)) / (opts.bound_ratio * max(math.sqrt(1.0), 1.0))
    target_bound = (1.0 + r) / (1.0 + r + r * r)
    expected_bound = 0.10 * 1.0 + 0.90 * target_bound
    assert math.isclose(sc[4].item(), expected_bound, rel_tol=1e-5)

    # 2. Empty shard on step=1 must use eff_decay=0.0 (exact overwrite)
    sc_empty = torch.tensor([99.0, 99.0, 99.0, 1.0, 1.0, 7.0], dtype=torch.float32)
    sync_empty_fsdp_shard(sc_empty, step=1, opts=opts, scratch_synced=False)
    assert sc_empty[:3].abs().max().item() == 0.0
    assert sc_empty[5].item() == 0.0
    assert math.isclose(sc_empty[3].item(), 2.0, rel_tol=1e-6)


def test_fsdp_multirank_gloo_matches_unsharded_parity(tmp_path: Path) -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")

    cases: List[Tuple[Any, bool]] = [
        (buffer_mode, fused_single_pass)
        for buffer_mode in (2, 1, "t1", "t2")
        for fused_single_pass in (True, False)
    ]

    gen = torch.Generator().manual_seed(42)
    full_params = [
        torch.randn(128, generator=gen, dtype=torch.float32),
        torch.randn(96, generator=gen, dtype=torch.float32),
    ]
    step_grads = [
        [torch.randn(128, generator=gen, dtype=torch.float32), torch.randn(96, generator=gen, dtype=torch.float32)]
        for _ in range(4)
    ]

    # Reference single-rank unsharded runs across all (buffer, fused_single_pass) combinations
    ref_runs: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
    for buffer_mode, fused_single_pass in cases:
        ref_params = [p.clone().detach() for p in full_params]
        ref_opt = LuminaV(
            ref_params,
            lr=1e-2,
            weight_decay=0.05,
            buffer=buffer_mode,
            cautious=True,
            bound=True,
            bound_type="radial",
            bound_ratio=0.05,
            stochastic_rounding=False,
            fused_single_pass=fused_single_pass,
            fsdp_sync=False,
            execution="eager",
            prewarm_jit=False,
            seed=1337,
        )
        for grads_for_step in step_grads:
            for p, g in zip(ref_params, grads_for_step):
                p.grad = g.clone()
            ref_opt.step()
        ref_scratches = [ref_opt.state[p]["scratch"].clone() for p in ref_params]
        ref_runs.append((ref_params, ref_scratches))

    # Reuse one 2-rank Gloo process group across all 8 combinations to avoid repeated spawn overhead.
    world_size = 2
    store_path = str(tmp_path / "gloo_store_parity_batch")
    out_dir = tmp_path / "out_parity_batch"
    out_dir.mkdir(parents=True, exist_ok=True)

    mp.spawn(
        _fsdp_parity_batch_worker,
        args=(world_size, store_path, str(out_dir), cases, full_params, step_grads),
        nprocs=world_size,
        join=True,
    )

    r0_all: List[Dict[str, Any]] = torch.load(out_dir / "rank_0.pt", weights_only=True)["results"]
    r1_all: List[Dict[str, Any]] = torch.load(out_dir / "rank_1.pt", weights_only=True)["results"]

    for case_idx, (buffer_mode, fused_single_pass) in enumerate(cases):
        ref_params, ref_scratches = ref_runs[case_idx]
        r0 = r0_all[case_idx]
        r1 = r1_all[case_idx]
        for idx, ref_p in enumerate(ref_params):
            merged = torch.cat([r0["params"][idx], r1["params"][idx]], dim=0)
            assert torch.allclose(merged, ref_p, atol=1e-5, rtol=1e-5), (
                f"FSDP sharded mismatch for buffer={buffer_mode}, fused={fused_single_pass}, param={idx}"
            )
            assert torch.allclose(r0["scratches"][idx][3:5], r1["scratches"][idx][3:5], atol=1e-6, rtol=1e-6)
            assert torch.allclose(r0["scratches"][idx][3:5], ref_scratches[idx][3:5], atol=1e-5, rtol=1e-5)


def test_fsdp_multirank_empty_shard_no_deadlock_and_synced_scales(tmp_path: Path) -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")

    cases: List[Tuple[int, bool]] = [
        (num_params, fused_single_pass)
        for num_params in (1, 3)
        for fused_single_pass in (True, False)
    ]
    world_size = 2
    store_path = str(tmp_path / "empty_store_batch")
    out_dir = tmp_path / "empty_out_batch"
    out_dir.mkdir(parents=True, exist_ok=True)

    mp.spawn(
        _fsdp_empty_shard_batch_worker,
        args=(world_size, store_path, str(out_dir), cases),
        nprocs=world_size,
        join=True,
    )

    r0_all: List[List[torch.Tensor]] = torch.load(out_dir / "empty_rank_0.pt", weights_only=True)["results"]
    r1_all: List[List[torch.Tensor]] = torch.load(out_dir / "empty_rank_1.pt", weights_only=True)["results"]
    for case_idx, (num_params, _) in enumerate(cases):
        r0_sc = r0_all[case_idx]
        r1_sc = r1_all[case_idx]
        for idx in range(num_params):
            assert torch.allclose(r0_sc[idx][3:5], r1_sc[idx][3:5], atol=1e-6, rtol=1e-6)
            assert r0_sc[idx][:3].abs().max().item() == 0.0
            assert r1_sc[idx][:3].abs().max().item() == 0.0


def _fsdp2_dtensor_batch_worker(
    rank: int,
    world_size: int,
    store_path: str,
    out_dir: str,
    cases: List[Tuple[str, bool, str]],
    hsdp_2d: bool,
) -> None:
    import torch.nn as nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    _configure_gloo_env()
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        mesh = (
            init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
            if hsdp_2d
            else init_device_mesh("cpu", (world_size,))
        )
        results: List[Dict[str, Any]] = []
        for dtype_name, sr, master_weights in cases:
            dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
            torch.manual_seed(42)
            model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16)).to(dtype=dtype)
            for m in model:
                if isinstance(m, nn.Linear):
                    fully_shard(m, mesh=mesh)
            fully_shard(model, mesh=mesh)

            params = list(model.parameters())
            opt = LuminaV(
                params,
                lr=1e-2,
                buffer="t2",
                cautious=True,
                bound=True,
                bound_type="radial",
                stochastic_rounding=sr,
                master_weights=master_weights,  # type: ignore[arg-type]
                fsdp_sync=True,
                execution="eager",
                prewarm_jit=False,
                seed=1337,
            )
            torch.manual_seed(99)
            x = torch.randn(4, 32, dtype=dtype)
            for _ in range(3):
                opt.zero_grad()
                loss = model(x).float().pow(2).mean()
                loss.backward()
                opt.step()

            results.append(
                {
                    "full_params": [p.full_tensor().detach().float().clone() for p in params],
                    "scratches": [opt.state[p]["scratch"].clone() for p in params],
                    "all_state_dtensor": all(isinstance(opt.state[p]["exp_avg"], DTensor) for p in params),
                }
            )
        torch.save({"results": results}, Path(out_dir) / f"dt_rank_{rank}.pt")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _has_fsdp2() -> bool:
    try:
        from torch.distributed.device_mesh import init_device_mesh  # noqa: F401
        from torch.distributed.fsdp import fully_shard  # noqa: F401
        from torch.distributed.tensor import DTensor  # noqa: F401

        return dist.is_available()
    except Exception:
        return False


@pytest.mark.parametrize(
    ("hsdp_2d", "world_size", "cases"),
    [
        pytest.param(
            False,
            2,
            [
                ("fp32", False, "none", 1e-5),
                ("bf16", False, "none", 1e-5),
                ("bf16", True, "none", 1e-2),
                ("fp16", True, "semi", 1e-4),
            ],
            id="fsdp2_1d_world2",
        ),
        pytest.param(
            True,
            4,
            [
                ("fp32", False, "none", 1e-5),
            ],
            id="hsdp_2d_world4",
        ),
    ],
)
def test_fsdp2_fully_shard_dtensor_and_hsdp_2d(
    tmp_path: Path,
    hsdp_2d: bool,
    world_size: int,
    cases: List[Tuple[str, bool, str, float]],
) -> None:
    if not _has_fsdp2():
        pytest.skip("PyTorch FSDP2 (fully_shard / DTensor) is not available")

    import torch.nn as nn

    ref_runs: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
    for dtype_name, sr, master_weights, _ in cases:
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
        torch.manual_seed(42)
        ref_model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16)).to(dtype=dtype)
        ref_opt = LuminaV(
            ref_model.parameters(),
            lr=1e-2,
            buffer="t2",
            cautious=True,
            bound=True,
            bound_type="radial",
            stochastic_rounding=sr,
            master_weights=master_weights,  # type: ignore[arg-type]
            fsdp_sync=False,
            execution="eager",
            prewarm_jit=False,
            seed=1337,
        )
        torch.manual_seed(99)
        x = torch.randn(4, 32, dtype=dtype)
        for _ in range(3):
            ref_opt.zero_grad()
            loss = ref_model(x).float().pow(2).mean()
            loss.backward()
            ref_opt.step()
        ref_runs.append(
            (
                [p.detach().float().clone() for p in ref_model.parameters()],
                [ref_opt.state[p]["scratch"].clone() for p in ref_model.parameters()],
            )
        )

    out_dir = tmp_path / f"fsdp2_hsdp{int(hsdp_2d)}_w{world_size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    store_path = str(out_dir / "store")
    worker_cases = [(dt, sr, mw) for dt, sr, mw, _ in cases]
    mp.spawn(
        _fsdp2_dtensor_batch_worker,
        args=(world_size, store_path, str(out_dir), worker_cases, hsdp_2d),
        nprocs=world_size,
        join=True,
    )
    r0_all: List[Dict[str, Any]] = torch.load(out_dir / "dt_rank_0.pt", weights_only=True)["results"]
    for case_idx, (dtype_name, sr, master_weights, atol) in enumerate(cases):
        r0 = r0_all[case_idx]
        ref_params, ref_scratches = ref_runs[case_idx]
        assert r0["all_state_dtensor"] is True, f"Expected DTensor state for {(dtype_name, sr, master_weights)}"
        for p_f, p_r, sc_f, sc_r in zip(r0["full_params"], ref_params, r0["scratches"], ref_scratches):
            assert torch.isfinite(p_f).all()
            assert torch.allclose(p_f, p_r, atol=atol, rtol=atol), (
                f"FSDP2 mismatch for dtype={dtype_name}, sr={sr}, master_weights={master_weights}, hsdp_2d={hsdp_2d}"
            )
            if not sr:
                assert torch.allclose(sc_f[3:5], sc_r[3:5], atol=1e-5, rtol=1e-5)


def test_warn_plain_tensor_fsdp_sync_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import warnings
    from luminamoon.optimizer.backends.fsdp import warn_plain_tensor_fsdp_sync

    monkeypatch.delenv("LUMINAMOON_SUPPRESS_WARNINGS", raising=False)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    plain_p = torch.nn.Parameter(torch.randn(8))
    opt_plain = types.SimpleNamespace()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_plain_tensor_fsdp_sync(opt_plain, [plain_p])
        warn_plain_tensor_fsdp_sync(opt_plain, [plain_p])
    assert len(caught) == 1
    assert "fsdp_sync=True is enabled on plain tensors" in str(caught[0].message)
    assert "DDP" in str(caught[0].message)

    # Silent on FSDP1 FlatParameter and DTensor-like objects (individually or combined).
    flat_p = torch.nn.Parameter(torch.randn(8))
    setattr(flat_p, "_is_flat_param", True)
    dt_p = types.SimpleNamespace(to_local=lambda: plain_p, device_mesh=object(), placements=())
    for sharded_group in ([flat_p], [dt_p], [flat_p, dt_p]):
        opt_sh = types.SimpleNamespace()
        with warnings.catch_warnings(record=True) as caught_sh:
            warnings.simplefilter("always")
            warn_plain_tensor_fsdp_sync(opt_sh, sharded_group)
        assert len(caught_sh) == 0

    # Mixed sharded + plain parameter groups MUST still warn so replicated params cannot diverge silently.
    for mixed_group in ([dt_p, plain_p], [flat_p, plain_p]):
        opt_mix = types.SimpleNamespace()
        with warnings.catch_warnings(record=True) as caught_mix:
            warnings.simplefilter("always")
            warn_plain_tensor_fsdp_sync(opt_mix, mixed_group)
        assert len(caught_mix) == 1
        assert "fsdp_sync=True is enabled on plain tensors" in str(caught_mix[0].message)

    # Standalone NumPy mode must not invoke torch.distributed fsdp_sync warning/collectives.
    import numpy as np

    w_np = np.ones(8, dtype=np.float32)
    g_np = np.full(8, 0.1, dtype=np.float32)
    opt_np = LuminaV([w_np], lr=1e-2, fsdp_sync=True, execution="scalar", prewarm_jit=False)
    with warnings.catch_warnings(record=True) as caught_np:
        warnings.simplefilter("always")
        opt_np.step(grads=[g_np])
    assert not any("fsdp_sync=True is enabled on plain tensors" in str(w.message) for w in caught_np)

    # attach_in_backward(warn=False) suppresses the plain-tensor fsdp_sync warning as well.
    p_ib = torch.nn.Parameter(torch.ones(8, dtype=torch.float32))
    opt_ib = LuminaV([p_ib], lr=1e-2, fsdp_sync=True, execution="eager", prewarm_jit=False)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "luminamoon.optimizer.backends.fsdp.extract_shard_element_offsets",
        lambda *args, **kwargs: [0],
    )
    ctrl = opt_ib.attach_in_backward(warn=False)
    try:
        with warnings.catch_warnings(record=True) as caught_ib:
            warnings.simplefilter("always")
            p_ib.sum().backward()
    finally:
        ctrl.detach()
    assert ctrl.stepped_in_pass == 1
    assert not any("fsdp_sync=True is enabled on plain tensors" in str(w.message) for w in caught_ib)

    # Silent when LUMINAMOON_SUPPRESS_WARNINGS=1 is set.
    monkeypatch.setenv("LUMINAMOON_SUPPRESS_WARNINGS", "1")
    opt_sup = types.SimpleNamespace()
    with warnings.catch_warnings(record=True) as caught_sup:
        warnings.simplefilter("always")
        warn_plain_tensor_fsdp_sync(opt_sup, [plain_p])
    assert len(caught_sup) == 0


def test_prepare_docs_overview_preserves_navigation_sidebar() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prepare_docs", Path(__file__).resolve().parents[1] / "tools" / "prepare_docs.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.inject_search_frontmatter("# Loomy\n", "overview.md")
    assert "boost: 1.2" in out
    assert "hide:" not in out
    assert "navigation" not in out


def test_prepare_docs_guards_destructive_dirs_and_relative_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import os
    import subprocess
    import sys

    spec = importlib.util.spec_from_file_location(
        "prepare_docs", Path(__file__).resolve().parents[1] / "tools" / "prepare_docs.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo = tmp_path / "repo"
    (repo / "docs" / "en").mkdir(parents=True)
    (repo / "docs" / "README.md").write_text("# Home\n", encoding="utf-8")
    (repo / "docs" / "en" / "01_guide.md").write_text("# Guide\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing to remove"):
        mod.prepare_docs(repo, repo)
    with pytest.raises(ValueError, match="Refusing to remove"):
        mod.prepare_docs(repo, repo.parent)
    with pytest.raises(ValueError, match="Refusing to remove"):
        mod.prepare_docs(repo, repo / "docs" / "en")
    assert (repo / "docs" / "en" / "01_guide.md").exists()

    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("safe\n", encoding="utf-8")
    link_dir = tmp_path / "link_docs"
    link_created = False
    try:
        os.symlink(victim, link_dir, target_is_directory=True)
        link_created = True
    except OSError:
        if os.name == "nt":
            res = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_dir), str(victim)],
                capture_output=True,
                check=False,
            )
            link_created = res.returncode == 0
    if link_created:
        monkeypatch.setattr(
            sys,
            "argv",
            ["prepare_docs.py", "--repo-root", str(repo), "--docs-dir", str(link_dir)],
        )
        with pytest.raises(ValueError, match="Refusing to remove"):
            mod.main()
        assert (victim / "keep.txt").exists()

    monkeypatch.chdir(tmp_path)
    mod.prepare_docs(Path("repo"), Path("rel_out"))
    assert (tmp_path / "rel_out" / "README.md").exists()
