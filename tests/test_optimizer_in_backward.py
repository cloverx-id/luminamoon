"""Tests for in-backward parameter stepping on LuminaV."""

from __future__ import annotations

import copy
import gc
import threading
import time
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from luminamoon.optimizer import InBackwardController, LuminaV, attach_in_backward


def _make_mlp(hidden: int = 32, depth: int = 4, dtype: torch.dtype = torch.float32) -> nn.Sequential:
    torch.manual_seed(2026)
    layers: list[nn.Module] = []
    for i in range(depth):
        layers.append(nn.Linear(hidden, hidden, bias=(i % 2 == 0)))
        if i < depth - 1:
            layers.append(nn.GELU())
    return nn.Sequential(*layers).to(dtype=dtype)


@pytest.mark.parametrize("buffer_mode", [2, 1, "t1", "t2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_in_backward_bit_exact_parity_across_buffers_and_dtypes(
    buffer_mode: int | str,
    dtype: torch.dtype,
) -> None:
    model_ref = _make_mlp(hidden=24, depth=4, dtype=dtype)
    model_ib = copy.deepcopy(model_ref)

    opt_kwargs = dict(
        lr=2e-3,
        weight_decay=0.05,
        buffer=buffer_mode,
        stochastic_rounding=True,
        bound=True,
        cautious=True,
        execution="eager",
        seed=777,
    )
    ref_groups = [
        {"params": list(model_ref[0].parameters()), "lr": 1e-3, "weight_decay": 0.01},
        {"params": [p for m in list(model_ref)[1:] for p in m.parameters()]},
    ]
    ib_groups = [
        {"params": list(model_ib[0].parameters()), "lr": 1e-3, "weight_decay": 0.01},
        {"params": [p for m in list(model_ib)[1:] for p in m.parameters()]},
    ]
    opt_ref = LuminaV(ref_groups, **opt_kwargs)
    opt_ib = LuminaV(ib_groups, **opt_kwargs)
    ctrl = opt_ib.attach_in_backward(clear_grad=True)
    assert isinstance(ctrl, InBackwardController)
    assert ctrl.attached and ctrl.enabled
    assert ctrl.num_hooks == sum(1 for p in model_ib.parameters() if p.requires_grad)

    try:
        torch.manual_seed(99)
        for step_idx in range(4):
            x = torch.randn(6, 24, dtype=dtype)
            target = torch.randn(6, 24, dtype=dtype)

            opt_ref.zero_grad(set_to_none=True)
            loss_ref = (model_ref(x) - target).pow(2).mean()
            loss_ref.backward()
            opt_ref.step()

            loss_ib = (model_ib(x) - target).pow(2).mean()
            loss_ib.backward()
            stepped = ctrl.finish_step()
            assert stepped == ctrl.num_hooks
            assert all(p.grad is None for p in model_ib.parameters())

            for p_ref, p_ib in zip(model_ref.parameters(), model_ib.parameters()):
                max_diff = float((p_ref.detach().float() - p_ib.detach().float()).abs().max().item())
                assert max_diff == 0.0, f"buffer={buffer_mode}, dtype={dtype}, step={step_idx}: diff={max_diff}"
                assert opt_ib.state[p_ib]["step"] == opt_ref.state[p_ref]["step"] == step_idx + 1
    finally:
        ctrl.detach()

    assert not ctrl.attached
    assert ctrl.num_hooks == 0


def test_in_backward_bit_exact_with_auto_execution_and_fuse_tensors() -> None:
    for fuse in (False, True):
        model_ref = _make_mlp(hidden=32, depth=3, dtype=torch.float32)
        model_ib = copy.deepcopy(model_ref)
        opt_ref = LuminaV(model_ref.parameters(), lr=1e-3, buffer="t2", fuse_tensors=fuse, execution="auto", seed=19)
        opt_ib = LuminaV(model_ib.parameters(), lr=1e-3, buffer="t2", fuse_tensors=fuse, execution="auto", seed=19)

        with opt_ib.attach_in_backward() as ctrl:
            torch.manual_seed(123)
            for _ in range(3):
                x = torch.randn(4, 32)
                opt_ref.zero_grad(set_to_none=True)
                model_ref(x).pow(2).mean().backward()
                opt_ref.step()

                model_ib(x).pow(2).mean().backward()
                ctrl.finish_step()

        assert not ctrl.attached
        for p_ref, p_ib in zip(model_ref.parameters(), model_ib.parameters()):
            assert torch.equal(p_ref.detach(), p_ib.detach())


def test_in_backward_reduces_peak_live_grad_bytes() -> None:
    model = _make_mlp(hidden=64, depth=8, dtype=torch.float32)
    params = list(model.parameters())
    full_grad_bytes = sum(p.numel() * p.element_size() for p in params)
    opt = LuminaV(params, lr=1e-3, buffer="t2", execution="eager")

    live_samples: list[int] = []
    ctrl = attach_in_backward(opt, clear_grad=True)
    probe_handles = [
        p.register_post_accumulate_grad_hook(
            lambda _t: live_samples.append(
                sum(q.grad.numel() * q.grad.element_size() for q in params if q.grad is not None)
            )
        )
        for p in params
    ]
    try:
        x = torch.randn(4, 64)
        model(x).pow(2).mean().backward()
        ctrl.finish_step()
    finally:
        for h in probe_handles:
            h.remove()
        ctrl.detach()

    assert all(p.grad is None for p in params)
    assert live_samples
    assert max(live_samples) < full_grad_bytes * 0.4


def test_in_backward_gradient_accumulation_and_exception_restore() -> None:
    model_ref = _make_mlp(hidden=16, depth=3)
    model_ib = copy.deepcopy(model_ref)
    opt_ref = LuminaV(model_ref.parameters(), lr=2e-3, buffer="t2", execution="eager", seed=5)
    opt_ib = LuminaV(model_ib.parameters(), lr=2e-3, buffer="t2", execution="eager", seed=5)
    ctrl = opt_ib.attach_in_backward(clear_grad=True)

    try:
        torch.manual_seed(42)
        batches = [torch.randn(4, 16) for _ in range(4)]

        opt_ref.zero_grad(set_to_none=True)
        for bx in batches:
            (model_ref(bx).pow(2).mean() / 4.0).backward()
        opt_ref.step()

        for bx in batches[:-1]:
            with ctrl.accumulate():
                assert not ctrl.enabled
                (model_ib(bx).pow(2).mean() / 4.0).backward()
            assert ctrl.enabled
        assert ctrl.stepped_in_pass == 0
        assert all(p.grad is not None for p in model_ib.parameters())

        (model_ib(batches[-1]).pow(2).mean() / 4.0).backward()
        assert ctrl.finish_step() == ctrl.num_hooks
        assert all(p.grad is None for p in model_ib.parameters())

        for p_ref, p_ib in zip(model_ref.parameters(), model_ib.parameters()):
            assert torch.equal(p_ref.detach(), p_ib.detach())

        with pytest.raises(RuntimeError, match="boom"):
            with ctrl.accumulate():
                raise RuntimeError("boom")
        assert ctrl.enabled is True
    finally:
        ctrl.detach()


def test_in_backward_scheduler_sync_and_context_manager_cleanup() -> None:
    model = _make_mlp(hidden=16, depth=2)
    opt = LuminaV(model.parameters(), lr=1e-2, buffer="t2", execution="eager")
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with opt.attach_in_backward() as ctrl:
            model(torch.randn(4, 16)).pow(2).mean().backward()
        sched.step()

    sched_warns = [w for w in caught if "lr_scheduler.step()" in str(w.message)]
    assert not sched_warns
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-3)
    assert not ctrl.attached

    # After context exit, backward must only populate gradients without stepping.
    before = [p.detach().clone() for p in model.parameters()]
    model(torch.randn(4, 16)).pow(2).mean().backward()
    assert all(p.grad is not None for p in model.parameters())
    for b, p in zip(before, model.parameters()):
        assert torch.equal(b, p.detach())


def test_in_backward_edge_cases_and_state_dict_roundtrip() -> None:
    # NumPy mode rejects in-backward attachment.
    p_np = np.ones(8, dtype=np.float32)
    opt_np = LuminaV([p_np], lr=1e-3)
    with pytest.raises(RuntimeError, match="PyTorch parameters"):
        opt_np.attach_in_backward()

    model = _make_mlp(hidden=16, depth=2)
    # Freeze the first layer before attaching.
    for p in model[0].parameters():
        p.requires_grad_(False)
    opt = LuminaV(model.parameters(), lr=1e-3, buffer="t2", execution="eager", seed=11)
    ctrl = opt.attach_in_backward(clear_grad=False)
    try:
        # Second controller on the same optimizer is rejected.
        with pytest.raises(RuntimeError, match="already attached"):
            opt.attach_in_backward()

        assert ctrl.num_hooks == sum(1 for p in model.parameters() if p.requires_grad)
        model(torch.randn(4, 16)).pow(2).mean().backward()
        assert ctrl.finish_step() == ctrl.num_hooks
        # clear_grad=False preserves gradients on stepped params.
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
        opt.zero_grad(set_to_none=True)

        # Unfreeze layer 0 and refresh hooks.
        for p in model[0].parameters():
            p.requires_grad_(True)
        ctrl.refresh()
        assert ctrl.num_hooks == sum(1 for p in model.parameters())

        # state_dict round-trip while attached keeps stepping working.
        snap = opt.state_dict()
        opt.load_state_dict(snap)
        model(torch.randn(4, 16)).pow(2).mean().backward()
        assert ctrl.finish_step() == ctrl.num_hooks
    finally:
        ctrl.detach()
        ctrl.detach()  # idempotent


def test_in_backward_rejects_sparse_grad_and_works_with_aot_eager_compile() -> None:
    emb = nn.Embedding(12, 8, sparse=True)
    opt_sparse = LuminaV(emb.parameters(), lr=1e-3, execution="eager")
    ctrl_sparse = opt_sparse.attach_in_backward()
    try:
        idx = torch.tensor([1, 3, 5])
        with pytest.raises(RuntimeError, match="sparse gradients"):
            emb(idx).sum().backward()
    finally:
        ctrl_sparse.detach()

    if hasattr(torch, "compile"):
        model_ref = _make_mlp(hidden=16, depth=2)
        model_ib = copy.deepcopy(model_ref)
        opt_ref = LuminaV(model_ref.parameters(), lr=1e-3, buffer="t2", execution="eager", seed=23)
        opt_ib = LuminaV(model_ib.parameters(), lr=1e-3, buffer="t2", execution="eager", seed=23)
        compiled_ib = torch.compile(model_ib, backend="aot_eager")
        with opt_ib.attach_in_backward() as ctrl:
            x = torch.randn(4, 16)
            model_ref(x).pow(2).mean().backward()
            opt_ref.step()
            compiled_ib(x).pow(2).mean().backward()
            assert ctrl.finish_step() == ctrl.num_hooks
        for p_ref, p_ib in zip(model_ref.parameters(), model_ib.parameters()):
            assert torch.equal(p_ref.detach(), p_ib.detach())


def test_in_backward_unretained_controller_stays_active_and_cleans_up_on_gc() -> None:
    model = _make_mlp(hidden=16, depth=2)
    params = list(model.parameters())
    before = [p.detach().clone() for p in params]

    opt = LuminaV(params, lr=1e-2, buffer="t2", execution="eager")
    # Intentionally discard the returned controller reference.
    opt.attach_in_backward(clear_grad=True)
    gc.collect()

    model(torch.randn(4, 16)).pow(2).mean().backward()
    assert all(p.grad is None for p in params)
    assert any(not torch.equal(b, p.detach()) for b, p in zip(before, params))

    # Dropping the optimizer must clean up registered hooks via weakref.finalize.
    del opt
    gc.collect()
    for p in params:
        hooks = getattr(p, "_post_accumulate_grad_hooks", None)
        assert not hooks

    after_gc = [p.detach().clone() for p in params]
    model(torch.randn(4, 16)).pow(2).mean().backward()
    assert all(p.grad is not None for p in params)
    for b, p in zip(after_gc, params):
        assert torch.equal(b, p.detach())


def test_in_backward_concurrent_hooks_serialize_active_auto_exec(monkeypatch: pytest.MonkeyPatch) -> None:
    import luminamoon.optimizer.in_backward as ib_mod

    p1 = nn.Parameter(torch.randn(16))
    p2 = nn.Parameter(torch.randn(16))
    opt = LuminaV([p1, p2], lr=1e-2, buffer="t2", execution="auto")
    monkeypatch.setattr(ib_mod, "resolve_auto_execution", lambda _o, _g: "eager")

    ctrl = opt.attach_in_backward(clear_grad=True)
    observed: list[object] = []
    orig_dispatch = opt._dispatch_cpu_batch

    def slow_dispatch(*args, **kwargs):
        observed.append(opt._active_auto_exec)
        time.sleep(0.02)
        assert opt._active_auto_exec == "eager"
        return orig_dispatch(*args, **kwargs)

    monkeypatch.setattr(opt, "_dispatch_cpu_batch", slow_dispatch)

    try:
        p1.grad = torch.ones_like(p1)
        p2.grad = torch.ones_like(p2)
        h1 = next(iter(p1._post_accumulate_grad_hooks.values()))  # type: ignore[union-attr]
        h2 = next(iter(p2._post_accumulate_grad_hooks.values()))  # type: ignore[union-attr]

        errors: list[BaseException] = []

        def run_hook(fn, param):
            try:
                fn(param)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=run_hook, args=(h1, p1))
        t2 = threading.Thread(target=run_hook, args=(h2, p2))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert not errors
        assert observed == ["eager", "eager"]
        assert opt._active_auto_exec is None
        assert ctrl.finish_step() == 2
        assert ctrl.total_param_steps == 2
    finally:
        ctrl.detach()


def test_in_backward_invalidates_auto_exec_on_config_or_determinism_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import luminamoon.optimizer.in_backward as ib_mod

    model = _make_mlp(hidden=16, depth=2)
    opt = LuminaV(model.parameters(), lr=1e-3, buffer="t2", execution="auto")

    calls: list[tuple[str, bool]] = []

    def fake_resolve(_opt, group):
        det = bool(torch.are_deterministic_algorithms_enabled())
        calls.append((str(group["momentum_type"]), det))
        return "eager" if (det or group["momentum_type"] == "rpm") else "simd"

    monkeypatch.setattr(ib_mod, "resolve_auto_execution", fake_resolve)
    seen_execs: list[object] = []
    orig_dispatch = opt._dispatch_cpu_batch

    def record_dispatch(*args, **kwargs):
        seen_execs.append(opt._active_auto_exec)
        return orig_dispatch(*args, **kwargs)

    monkeypatch.setattr(opt, "_dispatch_cpu_batch", record_dispatch)

    ctrl = opt.attach_in_backward(clear_grad=True)
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        assert calls[-1] == ("standard", prev_det)
        seen_execs.clear()

        opt.param_groups[0]["momentum_type"] = "rpm"
        torch.use_deterministic_algorithms(True)
        model(torch.randn(4, 16)).pow(2).mean().backward()
        assert ctrl.finish_step() == ctrl.num_hooks
        assert seen_execs and all(ex == "eager" for ex in seen_execs)
    finally:
        torch.use_deterministic_algorithms(prev_det)
        ctrl.detach()


def test_in_backward_clip_grad_norm_warning_and_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_mlp(hidden=16, depth=2)
    opt = LuminaV(model.parameters(), lr=1e-3, buffer="t2")
    monkeypatch.delenv("LUMINAMOON_SUPPRESS_WARNINGS", raising=False)

    with pytest.warns(UserWarning, match="clip_grad_norm_"):
        ctrl = opt.attach_in_backward(clear_grad=True)
    try:
        # Refreshing the same controller should not repeat the one-time notice.
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ctrl.refresh()
        assert not [w for w in caught if "clip_grad_norm_" in str(w.message)]
    finally:
        ctrl.detach()

    # Suppressible via warn=False
    import warnings

    with warnings.catch_warnings(record=True) as caught_kw:
        warnings.simplefilter("always")
        ctrl2 = opt.attach_in_backward(clear_grad=True, warn=False)
    try:
        assert not [w for w in caught_kw if "clip_grad_norm_" in str(w.message)]
    finally:
        ctrl2.detach()

    # Suppressible via environment variable
    monkeypatch.setenv("LUMINAMOON_SUPPRESS_WARNINGS", "1")
    with warnings.catch_warnings(record=True) as caught_env:
        warnings.simplefilter("always")
        ctrl3 = opt.attach_in_backward(clear_grad=True, warn=True)
    try:
        assert not [w for w in caught_env if "clip_grad_norm_" in str(w.message)]
    finally:
        ctrl3.detach()


def test_in_backward_warns_on_accidental_double_step_when_clear_grad_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_mlp(hidden=16, depth=2)
    opt = LuminaV(model.parameters(), lr=1e-3, buffer="t2")
    monkeypatch.delenv("LUMINAMOON_SUPPRESS_WARNINGS", raising=False)

    with pytest.warns(UserWarning, match="clip_grad_norm_"):
        ctrl = opt.attach_in_backward(clear_grad=False)
    try:
        model(torch.randn(4, 16)).pow(2).mean().backward()
        with pytest.warns(UserWarning, match="second step"):
            opt.step()
    finally:
        ctrl.detach()
