"""Tests for stable LuminaV fused FP16 grad-scale stepping, FusedFP16GradScaler, and experimental deprecation."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn as nn

from luminamoon.experimental.optimizer import (
    FusedFP16GradScaler as ExperimentalFusedFP16GradScaler,
    LuminaVFP16FusedExperimental,
)
from luminamoon.optimizer import FusedFP16GradScaler, LuminaV
from luminamoon.optimizer.torch_ops import _decode_state_f32


def test_stable_luminav_fp16_fused_scale_and_no_grad_mutation() -> None:
    torch.manual_seed(11)
    w0 = torch.randn(32, 32, dtype=torch.float32) * 0.02
    p_ref = nn.Parameter(w0.clone())
    p_scaled = nn.Parameter(w0.clone())

    opt_ref = LuminaV([p_ref], lr=6e-4, betas=(0.9, 0.95), cautious=True, stochastic_rounding=False)
    opt_scaled = LuminaV([p_scaled], lr=6e-4, betas=(0.9, 0.95), cautious=True, stochastic_rounding=False)

    for s in (1024.0, 4096.0, 512.0, 2048.0):
        g = torch.randn_like(w0) * 1e-4
        p_ref.grad = g.clone()
        g_scaled = g * s
        g_snap = g_scaled.clone()
        p_scaled.grad = g_scaled

        opt_ref.step(grad_scale=1.0)
        opt_scaled.step(grad_scale=torch.tensor(s, dtype=torch.float32))
        assert torch.equal(p_scaled.grad, g_snap)

    assert torch.allclose(p_scaled.detach(), p_ref.detach(), atol=1e-6, rtol=1e-5)
    assert torch.allclose(opt_scaled.state[p_scaled]["exp_avg"], opt_ref.state[p_ref]["exp_avg"], atol=1e-7, rtol=1e-5)


def test_stable_luminav_bitwise_bf16_state_and_scaler_overflow() -> None:
    p = nn.Parameter(torch.full((64,), 0.25, dtype=torch.float16))
    opt = LuminaV([p], lr=1e-3, buffer=2, momentum_type="rpm", variance_type="rtv", master_weights="none")
    scaler = FusedFP16GradScaler(init_scale=1024.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)

    for _ in range(2):
        loss = scaler.scale((p.float() ** 2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        scaler.step(opt)
        assert not scaler.last_step_skipped
        scaler.update()

    assert scaler.get_scale() == pytest.approx(2048.0)
    st = opt.state[p]
    assert st["exp_avg"].dtype == torch.float16
    assert st["exp_avg_sq"].dtype == torch.float16
    assert "master_param" not in st
    assert (_decode_state_f32(st["exp_avg_sq"]) > 0.0).all()

    w_before = p.detach().clone()
    step_before = int(st["step"])
    p.grad = torch.full_like(p, float("inf"))
    scaler.step(opt)
    assert scaler.last_step_skipped
    scaler.update()
    assert scaler.get_scale() == pytest.approx(1024.0)
    assert int(opt.state[p]["step"]) == step_before
    assert torch.equal(p.detach(), w_before)


@pytest.mark.parametrize("buffer_mode", [2, 1, "t1", "t2"])
@pytest.mark.parametrize("momentum_type", ["standard", "rpm"])
def test_stable_luminav_grad_scale_all_buffers_and_momentum(buffer_mode: object, momentum_type: str) -> None:
    torch.manual_seed(23)
    p = nn.Parameter(torch.randn(16, 16, dtype=torch.float16) * 0.05)
    opt = LuminaV(
        [p],
        lr=1e-3,
        buffer=buffer_mode,  # type: ignore[arg-type]
        momentum_type=momentum_type,  # type: ignore[arg-type]
        master_weights="none",
        stochastic_rounding=True,
    )
    scaler = FusedFP16GradScaler(init_scale=512.0)

    for _ in range(3):
        loss = scaler.scale((p.float() ** 2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        scaler.step(opt)
        scaler.update()

    assert torch.isfinite(p).all()
    assert int(opt.state[p]["step"]) == 3


def test_stable_luminav_grad_scale_radial_delegation_and_explicit_grads() -> None:
    torch.manual_seed(31)
    w0 = torch.randn(16, 16, dtype=torch.float32) * 0.1
    p_radial = nn.Parameter(w0.clone())
    opt_radial = LuminaV([p_radial], lr=1e-3, bound_type="radial")
    g = torch.randn_like(w0) * 1e-2
    g_scaled = g * 64.0
    g_snap = g_scaled.clone()
    p_radial.grad = g_scaled
    opt_radial.step(grad_scale=64.0)
    assert torch.equal(p_radial.grad, g_snap)
    assert torch.isfinite(p_radial).all()

    p_exp = nn.Parameter(w0.clone())
    opt_exp = LuminaV([p_exp], lr=1e-3, stochastic_rounding=False)
    p_ref = nn.Parameter(w0.clone())
    opt_ref = LuminaV([p_ref], lr=1e-3, stochastic_rounding=False)
    opt_exp.step(grads=[g * 128.0], grad_scale=128.0)
    opt_ref.step(grads=[g.clone()])
    assert torch.allclose(p_exp.detach(), p_ref.detach(), atol=1e-6, rtol=1e-5)


def test_stable_luminav_fp16_state_dict_roundtrip() -> None:
    torch.manual_seed(42)
    p1 = nn.Parameter(torch.randn(32, 32, dtype=torch.float16) * 0.05)
    opt1 = LuminaV([p1], lr=1e-3, buffer=2, momentum_type="rpm", master_weights="none")
    scaler1 = FusedFP16GradScaler(init_scale=2048.0)
    for _ in range(2):
        loss = scaler1.scale((p1.float() ** 2).mean())
        opt1.zero_grad(set_to_none=True)
        loss.backward()
        scaler1.step(opt1)
        scaler1.update()

    sd = opt1.state_dict(to_cpu=True)
    p2 = nn.Parameter(p1.detach().clone())
    opt2 = LuminaV([p2], lr=1e-3, buffer=2, momentum_type="rpm", master_weights="none")
    opt2.load_state_dict(sd)
    assert int(opt2.state[p2]["step"]) == int(opt1.state[p1]["step"])
    assert torch.equal(opt2.state[p2]["exp_avg"], opt1.state[p1]["exp_avg"])
    assert torch.equal(opt2.state[p2]["exp_avg_sq"], opt1.state[p1]["exp_avg_sq"])


def test_experimental_aliases_emit_deprecation_warning() -> None:
    p = nn.Parameter(torch.ones(8, dtype=torch.float16))
    with pytest.warns(DeprecationWarning, match=r"luminamoon\.optimizer\.LuminaV"):
        opt = LuminaVFP16FusedExperimental([p], lr=1e-3)
    assert isinstance(opt, LuminaV)

    with pytest.warns(DeprecationWarning, match=r"luminamoon\.optimizer\.FusedFP16GradScaler"):
        scaler = ExperimentalFusedFP16GradScaler()
    assert isinstance(scaler, FusedFP16GradScaler)

    # warn=False silences the deprecation warning for legacy callers.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = LuminaVFP16FusedExperimental([p], lr=1e-3, warn=False)
        _ = ExperimentalFusedFP16GradScaler(warn=False)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_mixed_groups_hooks_single_fire_and_triton_error_preserves_step() -> None:
    p_coord = nn.Parameter(torch.full((32,), 0.02, dtype=torch.float16))
    p_rad = nn.Parameter(torch.full((32,), 0.02, dtype=torch.float32))
    opt = LuminaV(
        [{"params": [p_coord], "bound_type": "coordinate"}, {"params": [p_rad], "bound_type": "radial"}],
        lr=1e-3,
        master_weights="none",
    )
    pre_seen: list[int] = []
    post_seen: list[int] = []
    opt.register_step_pre_hook(lambda o, _a, _kw: pre_seen.append(len(o.param_groups)))
    opt.register_step_post_hook(lambda o, _a, _kw: post_seen.append(len(o.param_groups)))

    p_coord.grad = torch.full((32,), 1.024e-3, dtype=torch.float16)
    p_rad.grad = torch.full((32,), 1.024e-2, dtype=torch.float32)
    opt.step(grad_scale=1024.0)
    assert pre_seen == [2]
    assert post_seen == [2]

    # Legacy experimental subclass must also delegate radial groups without error.
    p_rad2 = nn.Parameter(torch.full((16,), 0.02, dtype=torch.float32))
    opt_exp = LuminaVFP16FusedExperimental([p_rad2], lr=1e-3, bound_type="radial", warn=False)
    p_rad2.grad = torch.full((16,), 1.0, dtype=torch.float32)
    opt_exp.step(grad_scale=64.0)
    assert int(opt_exp.state[p_rad2]["step"]) == 1

    # Failed execution='triton' on CPU must not increment st['step'].
    p_cpu = nn.Parameter(torch.ones(8, dtype=torch.float16))
    opt_triton = LuminaV([p_cpu], lr=1e-3, execution="triton")
    p_cpu.grad = torch.ones_like(p_cpu)
    with pytest.raises(RuntimeError, match="Triton fused FP16 kernel is unavailable"):
        opt_triton.step(grad_scale=1.0)
    assert int(opt_triton.state[p_cpu]["step"]) == 0


def test_scaler_rejects_closure_and_checks_explicit_grads_and_mixed_dtypes() -> None:
    p16 = nn.Parameter(torch.ones(8, dtype=torch.float16))
    p32 = nn.Parameter(torch.ones(8, dtype=torch.float32))
    opt = LuminaV([p16, p32], lr=1e-3, master_weights="none")
    scaler = FusedFP16GradScaler(init_scale=64.0)

    with pytest.raises(NotImplementedError, match="does not support closures"):
        scaler.step(opt, lambda: 0.0)

    scaler.step(opt, grads=[torch.full_like(p16, float("inf")), torch.ones_like(p32)])
    assert scaler.last_step_skipped
    assert p16 not in opt.state

    p16.grad = torch.ones_like(p16)
    p32.grad = torch.full_like(p32, float("nan"))
    assert scaler.has_inf_or_nan(opt)


def test_fp16_b_safe_ratio_honored_when_grad_scale_is_none() -> None:
    torch.manual_seed(7)
    w0 = torch.randn(32, dtype=torch.float16) * 0.05
    p_a = nn.Parameter(w0.clone())
    p_b = nn.Parameter(w0.clone())
    opt_a = LuminaV([p_a], lr=5e-2, fp16_b_safe_ratio=0.01, fp16_b_safe_floor=1e-4, stochastic_rounding=False)
    opt_b = LuminaV([p_b], lr=5e-2, fp16_b_safe_ratio=0.01, fp16_b_safe_floor=1e-4, stochastic_rounding=False)
    g = torch.randn_like(w0) * 10.0
    p_a.grad = g.clone()
    p_b.grad = g.clone()
    opt_a.step()
    opt_b.step(grad_scale=1.0)
    assert torch.equal(p_a.detach(), p_b.detach())

