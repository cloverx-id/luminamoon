from __future__ import annotations

from typing import Any, List, Tuple

import pytest
import torch
import torch.nn as nn

from luminamoon.experimental import LuminaExperimentalWarning, reset_experimental_warnings
from luminamoon.experimental.optimizer import (
    LuminaVCautiousExperimental,
    is_triton_momentum_only_available,
)
from luminamoon.experimental.optimizer import _cautious_step as cautious_step_mod
from luminamoon.optimizer import LuminaV


@pytest.mark.parametrize("buffer", [2, 1, "t1", "t2"])
@pytest.mark.parametrize("cautious_mode,core_cautious", [("off", False), ("legacy", True)])
@pytest.mark.parametrize("fused_single_pass", [True, False])
@pytest.mark.parametrize("bound_type", ["coordinate", "radial"])
def test_cautious_experimental_matches_core_luminav_eager(
    buffer: int | str,
    cautious_mode: str,
    core_cautious: bool,
    fused_single_pass: bool,
    bound_type: str,
) -> None:
    """Verify 'off' and 'legacy' modes match core LuminaV eager within tolerance across all buffer modes."""
    torch.manual_seed(209)
    w0 = torch.randn(32, 24, dtype=torch.float32) * 0.25
    grads = [torch.randn(32, 24, dtype=torch.float32) * 0.1 for _ in range(6)]

    p_core = nn.Parameter(w0.clone())
    p_exp = nn.Parameter(w0.clone())

    opt_core = LuminaV(
        [p_core],
        lr=1e-2,
        weight_decay=0.02,
        buffer=buffer,  # type: ignore[arg-type]
        cautious=core_cautious,
        fused_single_pass=fused_single_pass,
        bound_type=bound_type,  # type: ignore[arg-type]
        execution="eager",
        fuse_tensors=False,
        stochastic_rounding=False,
    )
    opt_exp = LuminaVCautiousExperimental(
        [p_exp],
        lr=1e-2,
        weight_decay=0.02,
        buffer=buffer,  # type: ignore[arg-type]
        cautious_mode=cautious_mode,  # type: ignore[arg-type]
        fused_single_pass=fused_single_pass,
        bound_type=bound_type,  # type: ignore[arg-type]
        stochastic_rounding=False,
        warn=False,
    )

    for g in grads:
        p_core.grad = g.clone()
        p_exp.grad = g.clone()
        opt_core.step()
        opt_exp.step()

    assert torch.allclose(p_exp.detach(), p_core.detach(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("buffer", [2, 1, "t1", "t2"])
def test_cautious_momentum_only_keeps_direct_grad_when_momentum_opposes(buffer: int | str) -> None:
    """Eq. 5 property: opposing m_prev is masked to 0 while direct (1 - beta1^2) * g stays active."""
    p_mom = nn.Parameter(torch.ones(16, dtype=torch.float32))
    p_leg = nn.Parameter(torch.ones(16, dtype=torch.float32))

    opt_mom = LuminaVCautiousExperimental(
        [p_mom],
        lr=1e-2,
        weight_decay=0.0,
        buffer=buffer,  # type: ignore[arg-type]
        cautious_mode="momentum_only",
        fused_single_pass=False,
        bound=False,
        warn=False,
    )
    opt_leg = LuminaVCautiousExperimental(
        [p_leg],
        lr=1e-2,
        weight_decay=0.0,
        buffer=buffer,  # type: ignore[arg-type]
        cautious_mode="legacy",
        fused_single_pass=False,
        bound=False,
        warn=False,
    )

    for _ in range(5):
        p_mom.grad = torch.full_like(p_mom, 2.0)
        p_leg.grad = torch.full_like(p_leg, 2.0)
        opt_mom.step()
        opt_leg.step()

    mom_before = p_mom.detach().clone()
    leg_before = p_leg.detach().clone()

    p_mom.grad = torch.full_like(p_mom, -0.2)
    p_leg.grad = torch.full_like(p_leg, -0.2)
    opt_mom.step()
    opt_leg.step()

    assert torch.allclose(p_leg.detach(), leg_before, atol=1e-7)
    delta_mom = p_mom.detach() - mom_before
    assert (delta_mom > 0.0).all()
    assert (delta_mom.abs() < 1e-2 + 1e-6).all(), "Bounded |u| <= 1 invariant must hold"


@pytest.mark.parametrize("buffer", [2, 1, "t1", "t2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cautious_momentum_only_convergence_edge_cases_and_resume(
    buffer: int | str,
    dtype: torch.dtype,
) -> None:
    """Verify convergence, zero/NaN/Inf gradient handling, and state_dict resume across dtypes."""
    torch.manual_seed(223)
    w_star = torch.randn(24, 24, dtype=torch.float32) * 0.4
    p = nn.Parameter(torch.randn(24, 24, dtype=dtype) * 0.4)
    opt = LuminaVCautiousExperimental(
        [p],
        lr=3e-2,
        weight_decay=0.01,
        buffer=buffer,  # type: ignore[arg-type]
        cautious_mode="momentum_only",
        master_weights="none",
        stochastic_rounding=True,
        warn=False,
    )

    init_loss = ((p.detach().float() - w_star) ** 2).mean().item()
    # FP16 safety bound caps per-step updates at max(0.01*|p|, 1.5e-4), so allow more steps.
    n_steps = 70 if dtype == torch.float16 else 25
    for step in range(n_steps):
        opt.zero_grad()
        ((p.float() - w_star) ** 2).mean().backward()
        if step == 5 and p.grad is not None:
            p.grad.zero_()
        elif step == 10 and p.grad is not None:
            p.grad[0, 0] = float("nan")
            p.grad[0, 1] = float("inf")
        opt.step()

    final_loss = ((p.detach().float() - w_star) ** 2).mean().item()
    assert torch.isfinite(p).all() and p.dtype == dtype
    assert final_loss < init_loss * 0.6

    # Verify state_dict round-trip preserves FP32 master_param and state tensors without truncation.
    p_full = nn.Parameter(torch.randn(16, 16, dtype=dtype) * 0.2)
    opt_full = LuminaVCautiousExperimental(
        [p_full],
        lr=1e-2,
        buffer=buffer,  # type: ignore[arg-type]
        cautious_mode="momentum_only",
        master_weights="full",
        warn=False,
    )
    p_full.grad = torch.randn_like(p_full) * 0.1
    opt_full.step()
    orig_m = opt_full.state[p_full]["exp_avg"].clone()
    orig_mp = opt_full.state[p_full]["master_param"].clone() if dtype in (torch.bfloat16, torch.float16) else None
    sd = opt_full.state_dict()
    opt_full.load_state_dict(sd)
    st = opt_full.state[p_full]
    assert st["exp_avg"].dtype == torch.float32 and torch.equal(st["exp_avg"], orig_m)
    if orig_mp is not None:
        assert st["master_param"].dtype == torch.float32 and torch.equal(st["master_param"], orig_mp)
    p_full.grad = torch.randn_like(p_full) * 0.1
    opt_full.step()
    assert torch.isfinite(p_full).all()


def test_cautious_experimental_core_parity_and_edge_cases() -> None:
    """Verify sign underflow, momentum overflow, radial 1e20 fallback, RPM, state_dict, and CPU in_backward."""
    reset_experimental_warnings()
    p = nn.Parameter(torch.randn(8))
    with pytest.warns(LuminaExperimentalWarning):
        LuminaVCautiousExperimental([p], warn=True)
    with pytest.raises(ValueError, match="cautious_mode"):
        LuminaVCautiousExperimental([p], cautious_mode="invalid", warn=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cautious_clamp_min"):
        LuminaVCautiousExperimental([p], cautious_clamp_min=0.0, warn=False)
    with pytest.raises(ValueError, match="Conflicting"):
        LuminaVCautiousExperimental([p], cautious=False, cautious_mode="momentum_only", warn=False)
    with pytest.raises(ValueError, match="fuse_tensors=True"):
        LuminaVCautiousExperimental([p], fuse_tensors=True, cautious_mode="momentum_only", warn=False)

    # 1. Underflow-safe strict sign alignment (1e-24 * 1e-23 underflows FP32 product to 0.0).
    p_u = nn.Parameter(torch.ones(16, dtype=torch.float32))
    opt_u = LuminaVCautiousExperimental([p_u], lr=1e-2, buffer=1, cautious_mode="momentum_only", fused_single_pass=False, warn=False)
    p_u.grad = torch.full_like(p_u, 1e-23)
    opt_u.step()
    p_u.grad = torch.full_like(p_u, 1e-23)
    opt_u.step()
    assert opt_u.state[p_u]["scratch"][3].item() == pytest.approx(1.0, abs=1e-6)

    # 2. Extreme clamp_min + 1e18 gradient does not produce Inf/Inf = NaN in BF16 master_weights='full'.
    p_ov = nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    opt_ov = LuminaVCautiousExperimental(
        [p_ov], lr=1e-3, buffer="t1", cautious_mode="momentum_only",
        cautious_clamp_min=1e-25, master_weights="full", warn=False,
    )
    for g_val in (1e18, 1e18, -1e18):
        p_ov.grad = torch.full_like(p_ov, g_val)
        opt_ov.step()
    assert torch.isfinite(p_ov).all() and torch.isfinite(opt_ov.state[p_ov]["master_param"]).all()

    # 3. Radial bound FP64 norm_p overflow fallback at |p|=1e20 matches core LuminaV.
    p_r1 = nn.Parameter(torch.full((16,), 1e20, dtype=torch.float32))
    p_r2 = nn.Parameter(torch.full((16,), 1e20, dtype=torch.float32))
    opt_r1 = LuminaV([p_r1], lr=1e19, buffer="t2", cautious=True, bound_type="radial", execution="eager")
    opt_r2 = LuminaVCautiousExperimental([p_r2], lr=1e19, buffer="t2", cautious_mode="momentum_only", bound_type="radial", warn=False)
    p_r1.grad = torch.ones_like(p_r1)
    p_r2.grad = torch.ones_like(p_r2)
    opt_r1.step()
    opt_r2.step()
    assert opt_r2.state[p_r2]["scratch"][4].item() == pytest.approx(opt_r1.state[p_r1]["scratch"][4].item(), rel=1e-5)

    # 4. Shared LuminaV features: RPM on odd (3, 3) shape, ema_decay='auto', core state_dict import, CPU in_backward.
    p_rpm = nn.Parameter(torch.randn(3, 3, dtype=torch.float32))
    opt_rpm = LuminaVCautiousExperimental(
        [p_rpm], lr=1e-2, buffer="t2", momentum_type="rpm", ema_decay="auto",
        cautious_mode="momentum_only", warn=False,
    )
    for _ in range(3):
        p_rpm.grad = torch.randn_like(p_rpm) * 0.1
        opt_rpm.step()
    assert torch.isfinite(p_rpm).all()

    p_fp16 = nn.Parameter(torch.randn(8, 8, dtype=torch.float16) * 0.5)
    opt_core_fp16 = LuminaV([p_fp16], lr=1e-2, buffer=2, master_weights="none", execution="eager")
    p_fp16.grad = torch.randn_like(p_fp16) * 0.1
    opt_core_fp16.step()
    core_sd = opt_core_fp16.state_dict()
    opt_imp = LuminaVCautiousExperimental([p_fp16], lr=1e-2, buffer=2, master_weights="full", warn=False)
    opt_imp.load_state_dict(core_sd)
    assert opt_imp.state[p_fp16]["scratch"].shape == (6,)
    opt_imp.param_groups[0]["master_weights"] = "full"
    p_fp16.grad = torch.randn_like(p_fp16) * 0.1
    opt_imp.step()
    assert opt_imp.state[p_fp16]["exp_avg"].dtype == torch.float32
    assert opt_imp.state[p_fp16]["master_param"].dtype == torch.float32
    assert torch.isfinite(p_fp16).all()

    # CPU attach_in_backward, 0-numel skip, and float64 rejection.
    p_ib = nn.Parameter(torch.randn(16, dtype=torch.float32))
    opt_ib = LuminaVCautiousExperimental([p_ib], lr=1e-2, buffer=1, cautious_mode="momentum_only", warn=False)
    ctrl = opt_ib.attach_in_backward(clear_grad=True, warn=False)
    try:
        (p_ib.pow(2).sum()).backward()
        assert ctrl.finish_step() == 1
        assert opt_ib.state[p_ib]["step"] == 1
    finally:
        ctrl.detach()

    p_empty = nn.Parameter(torch.empty(0, dtype=torch.float32))
    opt_empty = LuminaVCautiousExperimental([p_empty], lr=1e-2, buffer=1, cautious_mode="momentum_only", warn=False)
    p_empty.grad = torch.empty(0, dtype=torch.float32)
    opt_empty.step()
    assert len(opt_empty.state) == 0

    p_f64 = nn.Parameter(torch.randn(4, dtype=torch.float64))
    opt_f64 = LuminaVCautiousExperimental([p_f64], warn=False)
    p_f64.grad = torch.randn_like(p_f64)
    with pytest.raises(ValueError, match="Unsupported dtype"):
        opt_f64.step()


def test_cautious_load_state_dict_and_add_param_group_preserve_flags() -> None:
    """Verify core LuminaV state_dict import preserves cautious flags and add_param_group validates bools."""
    p = nn.Parameter(torch.randn(12, dtype=torch.float32))
    sd_off = LuminaV([p], lr=1e-3, cautious=False, execution="eager").state_dict()
    opt_mom = LuminaVCautiousExperimental([p], lr=1e-3, cautious_mode="momentum_only", warn=False)
    opt_mom.load_state_dict(sd_off)
    assert opt_mom.param_groups[0]["cautious"] is False
    assert opt_mom.param_groups[0]["cautious_mode"] == "off"

    sd_on = LuminaV([p], lr=1e-3, cautious=True, execution="eager").state_dict()
    opt_off = LuminaVCautiousExperimental([p], lr=1e-3, cautious_mode="off", warn=False)
    opt_off.load_state_dict(sd_on)
    assert opt_off.param_groups[0]["cautious"] is True
    assert opt_off.param_groups[0]["cautious_mode"] == "momentum_only"

    p2 = nn.Parameter(torch.randn(12, dtype=torch.float32))
    opt_grp = LuminaVCautiousExperimental([{"params": [p], "cautious": True}], cautious_mode="off", warn=False)
    assert opt_grp.param_groups[0]["cautious"] is True
    assert opt_grp.param_groups[0]["cautious_mode"] == "momentum_only"
    with pytest.raises(ValueError, match="cautious must be a bool"):
        opt_grp.add_param_group({"params": [p2], "cautious": 0})


@pytest.mark.parametrize("bound_type", ["coordinate", "radial"])
@pytest.mark.parametrize("fused_single_pass", [True, False])
def test_cautious_fsdp_empty_shard_collective_parity_and_allow_collectives(
    monkeypatch: pytest.MonkeyPatch,
    bound_type: str,
    fused_single_pass: bool,
) -> None:
    """Verify empty FSDP shards execute the same collective count and match active rank sc[3]/sc[4]."""
    torch.manual_seed(271)
    p0 = nn.Parameter(torch.randn(16, dtype=torch.float32) * 0.5)
    g1 = torch.randn_like(p0) * 0.2
    g2 = torch.randn_like(p0) * 0.2
    m0 = torch.zeros_like(p0)
    sc0 = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    sc1 = sc0.clone()

    opt = LuminaVCautiousExperimental(
        [p0], lr=1e-2, buffer=1, cautious_mode="momentum_only",
        bound_type=bound_type, fused_single_pass=fused_single_pass, warn=False,  # type: ignore[arg-type]
    )
    group = dict(opt.param_groups[0])
    group["fsdp_sync"] = True

    with torch.no_grad():
        for step_num, g_cur in [(1, g1), (2, g2)]:
            rank0_calls: List[Tuple[torch.Tensor, float]] = []

            def _record_r0(sc: torch.Tensor, local_numel: int, process_groups: Any = (None,)) -> float:
                rank0_calls.append((sc[:3].clone(), float(local_numel)))
                return max(float(local_numel), 1.0)

            monkeypatch.setattr(cautious_step_mod, "sync_fsdp_scratch", _record_r0)
            cautious_step_mod.step_momentum_only_batch(
                group, [p0], [g_cur], [m0], [None], [None], [sc0], [step_num], [0], allow_collectives=True
            )

            r1_idx = 0

            def _replay_r1(sc: torch.Tensor, local_numel: int, process_groups: Any = (None,)) -> float:
                nonlocal r1_idx
                assert r1_idx < len(rank0_calls), "Empty shard issued more collectives than active shard"
                buf, tot = rank0_calls[r1_idx]
                r1_idx += 1
                sc[:3].copy_(buf)
                return max(tot, 1.0)

            monkeypatch.setattr(cautious_step_mod, "sync_fsdp_scratch", _replay_r1)
            p_empty = torch.empty(0, dtype=torch.float32)
            cautious_step_mod.step_momentum_only_batch(
                group, [p_empty], [None], [torch.empty(0)], [None], [None], [sc1], [step_num], [0], allow_collectives=True
            )
            assert r1_idx == len(rank0_calls), "Collective count mismatch between active and empty FSDP shards"
            assert torch.allclose(sc1[3:5], sc0[3:5], atol=1e-6, rtol=1e-5)

        # Verify allow_collectives=False suppresses sync_fsdp_scratch even when fsdp_sync=True.
        fired = 0

        def _forbid_sync(sc: torch.Tensor, local_numel: int, process_groups: Any = (None,)) -> float:
            nonlocal fired
            fired += 1
            return max(float(local_numel), 1.0)

        monkeypatch.setattr(cautious_step_mod, "sync_fsdp_scratch", _forbid_sync)
        cautious_step_mod.step_momentum_only_batch(
            group, [p0], [g2], [m0], [None], [None], [sc0], [3], [0], allow_collectives=False
        )
        assert fired == 0


def test_cautious_triton_execution_contract_on_cpu() -> None:
    """Verify execution='triton' raises on CPU and falls back to eager in deterministic mode."""
    p = nn.Parameter(torch.randn(16, dtype=torch.float32))
    opt = LuminaVCautiousExperimental(
        [p], lr=1e-2, buffer=1, cautious_mode="momentum_only", execution="triton", warn=False
    )
    p.grad = torch.randn_like(p) * 0.1
    with pytest.raises(RuntimeError):
        opt.step()

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        opt.step()
        assert opt.last_backend == "eager_momentum_only"
    finally:
        torch.use_deterministic_algorithms(prev_det)


@pytest.mark.skipif(
    not is_triton_momentum_only_available(),
    reason="CUDA GPU, Triton, and non-deterministic mode required for momentum-only parity check",
)
@pytest.mark.parametrize("buffer", [2, 1, "t1", "t2"])
@pytest.mark.parametrize("fused_single_pass", [True, False])
@pytest.mark.parametrize("bound_type", ["coordinate", "radial"])
def test_cuda_triton_momentum_only_matches_eager(
    buffer: int | str,
    fused_single_pass: bool,
    bound_type: str,
) -> None:
    """Verify CUDA Triton momentum-only kernel matches CPU eager across buffer, pass, and bound modes."""
    torch.manual_seed(241)
    w0 = torch.randn(64, 37, dtype=torch.float32) * 0.25
    grads = [torch.randn(64, 37, dtype=torch.float32) * 0.1 for _ in range(5)]

    p_cpu = nn.Parameter(w0.clone())
    p_gpu = nn.Parameter(w0.clone().cuda())
    opt_cpu = LuminaVCautiousExperimental(
        [p_cpu], lr=1e-2, weight_decay=0.02, buffer=buffer,  # type: ignore[arg-type]
        cautious_mode="momentum_only", fused_single_pass=fused_single_pass,
        bound_type=bound_type, execution="eager", stochastic_rounding=False, warn=False,  # type: ignore[arg-type]
    )
    opt_gpu = LuminaVCautiousExperimental(
        [p_gpu], lr=1e-2, weight_decay=0.02, buffer=buffer,  # type: ignore[arg-type]
        cautious_mode="momentum_only", fused_single_pass=fused_single_pass,
        bound_type=bound_type, execution="triton", stochastic_rounding=False, warn=False,  # type: ignore[arg-type]
    )
    for g in grads:
        p_cpu.grad = g.clone()
        p_gpu.grad = g.cuda()
        opt_cpu.step()
        opt_gpu.step()

    assert opt_gpu.last_backend == "triton_momentum_only"
    assert torch.allclose(p_gpu.detach().cpu(), p_cpu.detach(), atol=1e-5, rtol=1e-4)
