"""Unit, parity, overflow, and convergence tests for experimental FP16 fused-grad-scale optimizer."""

from __future__ import annotations

import sys
from typing import Any

import pytest
import torch
import torch.nn as nn

from luminamoon.experimental.optimizer import (
    FusedFP16GradScaler,
    LuminaVFP16FusedExperimental,
)
from luminamoon.experimental.optimizer._fp16_fused_kernels import (
    is_triton_fp16_fused_scale_available,
    launch_triton_fp16_fused_scale_step,
    step_eager_fp16_fused_scale,
)
from luminamoon.optimizer.torch_ops import _decode_state_f32


def test_bitwise_bf16_state_promotion_and_6b_footprint() -> None:
    p = nn.Parameter(torch.full((64,), 0.02, dtype=torch.float16))
    opt = LuminaVFP16FusedExperimental([p], lr=6e-4, master_weights="none", warn=False)
    # Very small scaled gradient -> unscaled g ~ 1e-6 -> v ~ 1e-12 (underflows IEEE FP16, survives Bitwise-BF16).
    p.grad = torch.full((64,), 1.024e-3, dtype=torch.float16)
    opt.step(grad_scale=1024.0)

    st = opt.state[p]
    assert st["exp_avg"].dtype == torch.float16
    assert st["exp_avg_sq"].dtype == torch.float16
    assert "master_param" not in st
    # Decoded BF16-in-FP16 second moment must be strictly positive (not flushed to 0).
    v_dec = _decode_state_f32(st["exp_avg_sq"])
    assert (v_dec > 0.0).all()
    assert torch.isfinite(p).all()


def test_fused_inv_grad_scale_dynamic_invariance_and_no_grad_mutation() -> None:
    torch.manual_seed(17)
    w0 = torch.randn(32, 32, dtype=torch.float32) * 0.02
    p_ref = nn.Parameter(w0.clone())
    p_scaled = nn.Parameter(w0.clone())

    opt_ref = LuminaVFP16FusedExperimental(
        [p_ref], lr=6e-4, betas=(0.9, 0.95), cautious=True, stochastic_rounding=False, warn=False
    )
    opt_scaled = LuminaVFP16FusedExperimental(
        [p_scaled], lr=6e-4, betas=(0.9, 0.95), cautious=True, stochastic_rounding=False, warn=False
    )

    # Dynamic scale changes across steps must keep weights and moments aligned within FP32 tolerance.
    scales = [1024.0, 4096.0, 512.0, 2048.0, 256.0, 8192.0]
    for s in scales:
        g = torch.randn_like(w0) * 1e-4
        p_ref.grad = g.clone()
        g_scaled = g * s
        g_snapshot = g_scaled.clone()
        p_scaled.grad = g_scaled

        opt_ref.step(grad_scale=1.0)
        opt_scaled.step(grad_scale=torch.tensor(s, dtype=torch.float32))
        # p.grad must never be mutated in place.
        assert torch.equal(p_scaled.grad, g_snapshot)

    assert torch.allclose(p_scaled.detach(), p_ref.detach(), atol=1e-6, rtol=1e-5)
    assert torch.allclose(opt_scaled.state[p_scaled]["exp_avg"], opt_ref.state[p_ref]["exp_avg"], atol=1e-7, rtol=1e-5)
    assert torch.allclose(opt_scaled.state[p_scaled]["exp_avg_sq"], opt_ref.state[p_ref]["exp_avg_sq"], atol=1e-12, rtol=1e-5)


def test_fused_fp16_grad_scaler_overflow_backoff_growth_and_checkpoint() -> None:
    p = nn.Parameter(torch.full((16,), 0.5, dtype=torch.float16))
    opt = LuminaVFP16FusedExperimental([p], lr=1e-3, warn=False)
    scaler = FusedFP16GradScaler(init_scale=1024.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2, warn=False)

    # 1. Normal finite steps -> grows after 2 steps (1024 -> 2048).
    for _ in range(2):
        loss = scaler.scale((p.float() ** 2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        scaler.step(opt)
        assert not scaler.last_step_skipped
        scaler.update()
    assert scaler.get_scale() == pytest.approx(2048.0)

    # 2. Inject Inf -> step must skip, weights & optimizer step counter untouched, scale halves (2048 -> 1024).
    w_before = p.detach().clone()
    step_before = int(opt.state[p]["step"])
    p.grad = torch.full_like(p, float("inf"))
    scaler.step(opt)
    assert scaler.last_step_skipped
    scaler.update()
    assert torch.equal(p.detach(), w_before)
    assert int(opt.state[p]["step"]) == step_before
    assert scaler.get_scale() == pytest.approx(1024.0)
    assert scaler.total_skipped == 1

    # 3. Inject NaN -> also skips and backs off (1024 -> 512).
    p.grad = torch.full_like(p, float("nan"))
    scaler.step(opt)
    assert scaler.last_step_skipped
    scaler.update()
    assert scaler.get_scale() == pytest.approx(512.0)
    assert scaler.total_skipped == 2

    # 4. Idempotent second update() without step() does not double-decay.
    scaler.update()
    assert scaler.get_scale() == pytest.approx(512.0)

    # 5. State dict round-trip.
    sd = scaler.state_dict()
    scaler2 = FusedFP16GradScaler(warn=False)
    scaler2.load_state_dict(sd)
    assert scaler2.get_scale() == pytest.approx(512.0)
    assert scaler2.total_skipped == 2


def test_unlocked_fp16_bound_beats_legacy_clamp_and_supports_bf16_autocast() -> None:
    """Verify both Pure FP16 (T4 path) and FP16 weights + autocast(BF16) (sm_80+ path) match the FP32 baseline within tolerance."""
    torch.manual_seed(42)
    x = torch.randn(16, 32)
    target = torch.randn(16, 32)
    w_init = torch.randn(32, 32) * 0.02

    def _run(mode: str, cap: tuple[float, float] | None = None) -> float:
        w = nn.Parameter(w_init.clone().to(torch.float32 if mode == "fp32" else torch.float16))
        opt = LuminaVFP16FusedExperimental(
            [w],
            lr=1e-3,
            betas=(0.9, 0.95),
            fp16_b_safe_ratio=cap[0] if cap else None,
            fp16_b_safe_floor=cap[1] if cap else None,
            warn=False,
        )
        scaler = FusedFP16GradScaler(init_scale=1024.0, enabled=(mode != "fp32"), warn=False)
        loss_val = 0.0
        for _ in range(40):
            opt.zero_grad(set_to_none=True)
            if mode == "fp32":
                loss = ((x @ w - target) ** 2).mean()
            elif mode == "fp16_bf16_amp":
                if sys.platform == "win32":
                    # Avoid oneDNN Windows CPU bfloat16 GEMM STATUS_ILLEGAL_INSTRUCTION (0xc000001d) on heterogeneous CI VMs
                    # while preserving bit-exact BF16 operand quantization and FP16 weight gradients.
                    out_bf16 = (x.to(torch.bfloat16).float() @ w.to(torch.bfloat16).float()).to(torch.bfloat16)
                    loss = ((out_bf16 - target.to(torch.bfloat16)).to(torch.bfloat16) ** 2).mean()
                else:
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        loss = ((x.bfloat16() @ w - target.bfloat16()) ** 2).mean()
            else:
                loss = ((x.half() @ w - target.half()) ** 2).mean()
            loss_val = float(loss.item())
            scaler.scale(loss * 1e-2).backward()
            scaler.step(opt)
            scaler.update()
        return loss_val

    loss_fp32 = _run("fp32")
    loss_fp16_unlocked = _run("fp16")
    loss_fp16_bf16_amp = _run("fp16_bf16_amp")
    loss_fp16_choked = _run("fp16", cap=(0.01, 1.5e-4))

    assert abs(loss_fp16_unlocked - loss_fp32) < 0.03
    assert abs(loss_fp16_bf16_amp - loss_fp32) < 0.03
    assert loss_fp16_unlocked < loss_fp16_choked


def test_checkpoint_round_trip_and_validation() -> None:
    p = nn.Parameter(torch.randn(16, dtype=torch.float16) * 0.05)
    opt = LuminaVFP16FusedExperimental([p], lr=5e-4, warn=False)
    p.grad = torch.randn_like(p) * 1e-2
    opt.step(grad_scale=256.0)

    sd = opt.state_dict()
    assert sd["state"][0]["_fp16_state_format"] == "bf16_bits"
    m_before = _decode_state_f32(opt.state[p]["exp_avg"]).clone()

    p2 = nn.Parameter(p.detach().clone())
    opt2 = LuminaVFP16FusedExperimental([p2], lr=5e-4, warn=False)
    opt2.load_state_dict(sd)
    assert torch.equal(_decode_state_f32(opt2.state[p2]["exp_avg"]), m_before)

    for bad_scale in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            opt.step(grad_scale=bad_scale)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        LuminaVFP16FusedExperimental([p], fp16_b_safe_ratio=0.02, warn=False)


def test_math_parity_with_luminav_buffer2_fp32() -> None:
    """Verify LuminaVFP16FusedExperimental(grad_scale=1.0) matches LuminaV(buffer=2) on FP32."""
    from luminamoon.optimizer import LuminaV

    torch.manual_seed(99)
    w0 = torch.randn(32, 32, dtype=torch.float32) * 0.02
    p_prod = nn.Parameter(w0.clone())
    p_exp = nn.Parameter(w0.clone())

    opt_prod = LuminaV(
        [p_prod], lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1,
        bound=True, buffer=2, variance_type="rtv", cautious=False, execution="eager",
    )
    opt_exp = LuminaVFP16FusedExperimental(
        [p_exp], lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1,
        bound=True, variance_type="rtv", cautious=False, warn=False,
    )
    for _ in range(10):
        g = torch.randn_like(w0) * 1e-2
        p_prod.grad = g.clone()
        p_exp.grad = g.clone()
        opt_prod.step()
        opt_exp.step(grad_scale=1.0)
    assert torch.allclose(p_exp.detach(), p_prod.detach(), atol=1e-7, rtol=1e-6)


@pytest.mark.skipif(not is_triton_fp16_fused_scale_available(), reason="CUDA + Triton required")
def test_triton_vs_eager_parity_on_cuda() -> None:
    for buf in (2, 1, "t1", "t2"):
        torch.manual_seed(123)
        p_tr = torch.randn(4096, device="cuda", dtype=torch.float16) * 0.02
        p_eg = p_tr.clone()
        g = torch.randn(4096, device="cuda", dtype=torch.float16) * 0.5
        is_dual = buf in (2, "t2")
        m_tr = torch.zeros_like(p_tr)
        m_eg = torch.zeros_like(p_eg)
        v_tr = torch.zeros_like(p_tr) if is_dual else None
        v_eg = torch.zeros_like(p_eg) if is_dual else None
        sc_tr = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], device="cuda", dtype=torch.float32)
        sc_eg = sc_tr.clone()

        kwargs: dict[str, Any] = dict(
            master_p=None, grad=g, beta1=0.9, beta2=0.95, c1=1.0 / (0.05**0.5), c2=1e-8 * (0.05**0.5),
            lr=6e-4, weight_decay=0.1, eps=1e-8, inv_grad_scale=1.0 / 1024.0,
            bound=True, bound_ratio=0.05, bound_floor=0.01, fp16_b_safe_ratio=None, fp16_b_safe_floor=None,
            use_rtv=False, variance_temper=0.1, inv_sqrt_bc2_prev=0.0, use_sr=True,
            cautious=True, cautious_ema_beta=0.95, cautious_clamp_min=0.5, cautious_wd=False,
            seed=1337, step_num=1, buffer=buf, lam=0.30,
        )
        launch_triton_fp16_fused_scale_step(p=p_tr, exp_avg=m_tr, exp_avg_sq=v_tr, scratch=sc_tr, **kwargs)
        step_eager_fp16_fused_scale(p=p_eg, exp_avg=m_eg, exp_avg_sq=v_eg, scratch=sc_eg, **kwargs)

        assert torch.allclose(p_tr.float(), p_eg.float(), atol=1e-4, rtol=1e-3)
        assert torch.allclose(_decode_state_f32(m_tr), _decode_state_f32(m_eg), atol=1e-5, rtol=1e-3)
        assert torch.allclose(sc_tr, sc_eg, atol=1e-4, rtol=1e-4)


def test_state_dict_no_tensor_aliasing_and_scaler_bounds() -> None:
    torch.manual_seed(7)
    w0 = torch.randn(64, dtype=torch.float32) * 0.05
    p1 = nn.Parameter(w0.clone())
    opt1 = LuminaVFP16FusedExperimental([p1], lr=1e-3, warn=False)
    p1.grad = torch.randn_like(w0) * 0.01
    opt1.step(grad_scale=1.0)

    sd = opt1.state_dict()
    sd_exp_avg_before = sd["state"][0]["exp_avg"].clone()
    assert sd["state"][0]["exp_avg"].data_ptr() != opt1.state[p1]["exp_avg"].data_ptr()
    assert "_fp16_state_format" not in opt1.state[p1]
    p2 = nn.Parameter(p1.detach().clone())
    opt2 = LuminaVFP16FusedExperimental([p2], lr=1e-3, warn=False)
    opt2.load_state_dict(sd)

    assert opt1.state[p1]["exp_avg"].data_ptr() != opt2.state[p2]["exp_avg"].data_ptr()
    assert opt1.state[p1]["exp_avg_sq"].data_ptr() != opt2.state[p2]["exp_avg_sq"].data_ptr()
    assert opt1.state[p1]["scratch"].data_ptr() != opt2.state[p2]["scratch"].data_ptr()

    g_next = torch.randn_like(w0) * 0.02
    p1.grad = g_next.clone()
    opt1.step(grad_scale=1.0)
    assert torch.equal(sd["state"][0]["exp_avg"], sd_exp_avg_before)
    p2.grad = g_next.clone()
    opt2.step(grad_scale=1.0)
    assert torch.allclose(p1.detach(), p2.detach(), atol=1e-7, rtol=1e-6)

    scaler = FusedFP16GradScaler(init_scale=1024.0, min_scale=1.0, max_scale=4096.0, warn=False)
    bad = scaler.state_dict()
    bad["growth_factor"] = 1.0
    with pytest.raises(ValueError, match="growth_factor"):
        scaler.load_state_dict(bad)
    clamped = scaler.state_dict()
    clamped["scale"] = 99999.0
    scaler.load_state_dict(clamped)
    assert scaler.get_scale() == 4096.0


def test_oneway_stable_luminav_subclass_and_buffer_modes() -> None:
    from luminamoon.optimizer import LuminaV

    torch.manual_seed(23)
    for buf in (1, "t1", "t2"):
        # 1. FP32 math parity with stable LuminaV (cautious=False, sr=False) + dynamic grad_scale invariance
        w0 = torch.randn(64, dtype=torch.float32) * 0.05
        p_stable = nn.Parameter(w0.clone())
        p_fused = nn.Parameter(w0.clone())
        opt_stable = LuminaV([p_stable], lr=1e-3, weight_decay=0.05, buffer=buf, variance_type="rtv", cautious=False, stochastic_rounding=False)
        opt_fused = LuminaVFP16FusedExperimental([p_fused], lr=1e-3, weight_decay=0.05, buffer=buf, variance_type="rtv", cautious=False, stochastic_rounding=False, warn=False)
        assert isinstance(opt_fused, LuminaV)

        for sc in (1024.0, 2048.0, 512.0):
            g = torch.randn_like(w0) * 1e-3
            p_stable.grad = g.clone()
            g_scaled = g * sc
            g_snap = g_scaled.clone()
            p_fused.grad = g_scaled
            opt_stable.step()
            opt_fused.step(grad_scale=sc)
            assert torch.equal(p_fused.grad, g_snap)

        assert torch.allclose(p_fused.detach(), p_stable.detach(), atol=1e-6, rtol=1e-5)

        # 2. Pure FP16 4-byte/param footprint for single-buffer modes (1, t1) + Bitwise-BF16 subnormal survival
        p_fp16 = nn.Parameter(torch.full((64,), 0.02, dtype=torch.float16))
        opt_fp16 = LuminaVFP16FusedExperimental([p_fp16], lr=1e-3, buffer=buf, master_weights="none", warn=False)
        # Unscaled grad = 1e-8 (underflows IEEE FP16 5.96e-8, survives FP32-register fused inv_grad_scale -> Bitwise-BF16 m)
        p_fp16.grad = torch.full((64,), 1.024e-5, dtype=torch.float16)
        opt_fp16.step(grad_scale=1024.0)
        st = opt_fp16.state[p_fp16]
        assert (_decode_state_f32(st["exp_avg"]) > 0.0).all()
        if buf in (1, "t1"):
            assert "exp_avg_sq" not in st
        else:
            assert "exp_avg_sq" in st and (_decode_state_f32(st["exp_avg_sq"]) > 0.0).all()

        # 3. Verify state_dict round-trip
        sd = opt_fused.state_dict()
        p2 = nn.Parameter(p_fused.detach().clone())
        opt2 = LuminaVFP16FusedExperimental([p2], lr=1e-3, buffer=buf, cautious=False, stochastic_rounding=False, warn=False)
        opt2.load_state_dict(sd)
        g2 = torch.randn_like(w0) * 0.5
        p_fused.grad = g2.clone()
        p2.grad = g2.clone()
        opt_fused.step(grad_scale=512.0)
        opt2.step(grad_scale=512.0)
        assert torch.allclose(p_fused.detach(), p2.detach(), atol=1e-6, rtol=1e-5)


def test_cautious_ema_inheritance_mixed_groups_reconciliation_and_dtype_guards() -> None:
    from luminamoon.optimizer import LuminaV

    # 1. cautious_ema_beta=None inherits stable LuminaV ema_decay="auto" (0.95 for buf=1/t1, 0.80 for buf=2/t2)
    torch.manual_seed(31)
    for buf in (1, "t1"):
        w0 = torch.randn(64, dtype=torch.float32) * 0.05
        p_s, p_f = nn.Parameter(w0.clone()), nn.Parameter(w0.clone())
        opt_s = LuminaV([p_s], lr=1e-3, weight_decay=0.05, buffer=buf, cautious=True, stochastic_rounding=False)
        opt_f = LuminaVFP16FusedExperimental([p_f], lr=1e-3, weight_decay=0.05, buffer=buf, cautious=True, stochastic_rounding=False, warn=False)
        for _ in range(5):
            g = torch.randn_like(w0) * 1e-2
            p_s.grad = g.clone()
            p_f.grad = g * 512.0
            opt_s.step()
            opt_f.step(grad_scale=512.0)
        assert torch.allclose(opt_f.state[p_f]["scratch"][3], opt_s.state[p_s]["scratch"][3], atol=1e-5, rtol=1e-4)
        assert torch.allclose(p_f.detach(), p_s.detach(), atol=1e-5, rtol=1e-4)

    # 2. Mixed param_groups: coordinate group keeps fused FP32-register subnormal survival while radial group delegates
    p_std = nn.Parameter(torch.full((32,), 0.02, dtype=torch.float16))
    p_rad = nn.Parameter(torch.full((32,), 0.02, dtype=torch.float32))
    opt_mix = LuminaVFP16FusedExperimental(
        [{"params": [p_std], "buffer": 2, "bound_type": "coordinate"}, {"params": [p_rad], "buffer": 2, "bound_type": "radial"}],
        lr=1e-3,
        warn=False,
    )
    p_std.grad = torch.full((32,), 1.024e-5, dtype=torch.float16)
    p_rad.grad = torch.full((32,), 1.024e-2, dtype=torch.float32)
    opt_mix.step(grad_scale=1024.0)
    assert (_decode_state_f32(opt_mix.state[p_std]["exp_avg"]) > 0.0).all()
    assert opt_mix.last_backend == "eager"

    # 2b. Fused RPM parity across all 4 buffers (2, 1, t1, t2) + FP16 subnormal survival
    torch.manual_seed(41)
    for buf in (2, 1, "t1", "t2"):
        w0 = torch.randn(65, dtype=torch.float32) * 0.05  # odd length exercises tail pair guard
        p_s, p_f = nn.Parameter(w0.clone()), nn.Parameter(w0.clone())
        opt_s = LuminaV([p_s], lr=1e-3, weight_decay=0.05, buffer=buf, momentum_type="rpm", variance_type="rtv", cautious=False, stochastic_rounding=False)
        opt_f = LuminaVFP16FusedExperimental([p_f], lr=1e-3, weight_decay=0.05, buffer=buf, momentum_type="rpm", variance_type="rtv", cautious=False, stochastic_rounding=False, warn=False)
        for sc in (1024.0, 2048.0, 512.0):
            g = torch.randn_like(w0) * 1e-2
            p_s.grad = g.clone()
            p_f.grad = g * sc
            opt_s.step()
            opt_f.step(grad_scale=sc)
        assert torch.allclose(p_f.detach(), p_s.detach(), atol=1e-6, rtol=1e-5)

        p_h = nn.Parameter(torch.full((32,), 0.02, dtype=torch.float16))
        opt_h = LuminaVFP16FusedExperimental([p_h], lr=1e-3, buffer=buf, momentum_type="rpm", master_weights="none", warn=False)
        p_h.grad = torch.full((32,), 1.024e-5, dtype=torch.float16)
        opt_h.step(grad_scale=1024.0)
        assert (_decode_state_f32(opt_h.state[p_h]["exp_avg"]) > 0.0).all()

    # 3. Runtime state reconciliation (buffer 1 -> 2, master_weights none -> semi, cautious True -> False)
    p_rec = nn.Parameter(torch.full((32,), 0.05, dtype=torch.float16))
    opt_rec = LuminaVFP16FusedExperimental([p_rec], lr=1e-3, buffer=1, master_weights="none", cautious=True, warn=False)
    p_rec.grad = torch.full((32,), 1e-2, dtype=torch.float16)
    opt_rec.step(grad_scale=64.0)
    assert "exp_avg_sq" not in opt_rec.state[p_rec] and "master_param" not in opt_rec.state[p_rec]

    opt_rec.param_groups[0]["buffer"] = 2
    opt_rec.param_groups[0]["master_weights"] = "semi"
    opt_rec.param_groups[0]["cautious"] = False
    p_rec.grad = torch.full((32,), 1e-2, dtype=torch.float16)
    opt_rec.step(grad_scale=64.0)
    assert "exp_avg_sq" in opt_rec.state[p_rec] and "master_param" in opt_rec.state[p_rec]
    assert float(opt_rec.state[p_rec]["scratch"][3].item()) == 1.0

    # 4. load_state_dict resets stale scratch[3] when target optimizer has cautious=False
    p_src = nn.Parameter(torch.randn(32, dtype=torch.float32) * 0.05)
    opt_src = LuminaVFP16FusedExperimental([p_src], lr=1e-3, cautious=True, warn=False)
    p_src.grad = torch.randn_like(p_src)
    opt_src.step()
    sd = opt_src.state_dict()
    sd["param_groups"][0]["cautious"] = False
    p_dst = nn.Parameter(p_src.detach().clone())
    opt_dst = LuminaVFP16FusedExperimental([p_dst], lr=1e-3, cautious=False, warn=False)
    opt_dst.load_state_dict(sd)
    assert float(opt_dst.state[p_dst]["scratch"][3].item()) == 1.0

    # 5. Unsupported float64 dtype raises ValueError cleanly
    p_f64 = nn.Parameter(torch.randn(16, dtype=torch.float64))
    opt_f64 = LuminaVFP16FusedExperimental([p_f64], lr=1e-3, warn=False)
    p_f64.grad = torch.randn_like(p_f64)
    with pytest.raises(ValueError, match="Unsupported dtype"):
        opt_f64.step()

