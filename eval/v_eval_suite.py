from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

_base = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
_root = _base.parent if _base.name == "eval" else _base
for _p in [str(_root), str(_base), str(_root / "optimizer" / "reference"), str(_root / "python")]:
    if os.path.exists(_p):
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

try:
    from eval.modules.v_eval import (
        FP32MasterOptimizerWrapper,
        SimpleLion,
        TRACK_VA_TASKS,
        TRACK_VB_TASKS,
        VEVAL_CONTENDER_NAMES,
        VEvalRunMetrics,
        VEvalTaskSpec,
        build_veval_dataloader,
        build_veval_optimizer,
        compute_cosine_lr_with_warmup,
        compute_matrix_update_ratios,
        evaluate_veval_multiseed_verdict,
        evaluate_veval_pareto_verdict,
        load_official_veval_model,
        split_vision_parameter_groups,
    )
except ImportError:
    from modules.v_eval import (
        FP32MasterOptimizerWrapper,
        SimpleLion,
        TRACK_VA_TASKS,
        TRACK_VB_TASKS,
        VEVAL_CONTENDER_NAMES,
        VEvalRunMetrics,
        VEvalTaskSpec,
        build_veval_dataloader,
        build_veval_optimizer,
        compute_cosine_lr_with_warmup,
        compute_matrix_update_ratios,
        evaluate_veval_multiseed_verdict,
        evaluate_veval_pareto_verdict,
        load_official_veval_model,
        split_vision_parameter_groups,
    )


def _build_ci_vision_probe() -> nn.Module:
    """
    Minimal standard PyTorch vision probe containing standard nn.Conv2d, nn.BatchNorm2d,
    nn.GroupNorm, nn.LayerNorm, and nn.Linear layers to verify V-Eval parameter grouping
    and all symmetric optimizer contenders in CI without external model downloads.
    """
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, groups=16, bias=True),
        nn.GroupNorm(4, 16),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.LayerNorm(16),
        nn.Linear(16, 100, bias=True),
    )


def verify_veval_architecture(seed: int = 42) -> bool:
    """
    Executes a deterministic CI verification of the LSE-Methodology v2.0.0 Vision (V-Eval) protocol:
    1. Track V-A & Track V-B specification, LR grid alignment, & epoch-range validation.
    2. Decoupled Weight Decay Vision Parameter Grouping (split_vision_parameter_groups).
    3. 10-Contender Symmetric Matrix execution in torch.bfloat16 (including AdamW_BF16_SR,
       Cautious_AdamW_BF16, SimpleLion, and FP32MasterOptimizerWrapper checkpoint/GradScaler).
    4. Single-run and multi-seed Two-Class Acceptance criteria (Class I & Class II, CI_{90%},
       single_seed_ref guard, and Class II 2x worst-seed guard).
    """
    torch.manual_seed(seed)
    n_contenders = len(VEVAL_CONTENDER_NAMES)
    print(f"LSE-Methodology v2.0.0 Vision (V-Eval) Protocol & {n_contenders}-Contender CI Verification")
    print("-" * 76)

    all_tasks: Dict[str, VEvalTaskSpec] = {**TRACK_VA_TASKS, **TRACK_VB_TASKS}
    for code, spec in all_tasks.items():
        spec.validate_epochs(spec.default_epochs)
        lo, hi = spec.epoch_range
        spec.validate_epochs(lo)
        spec.validate_epochs(hi)
        warmup_lo = spec.scaled_warmup_epochs(lo)
        assert warmup_lo >= 1, f"Warmup epochs must be >= 1 for {code}"
        for contender in VEVAL_CONTENDER_NAMES:
            assert contender in spec.learning_rates, f"Missing LR grid for {contender} in {code}"
        res_str = f"{spec.resolution[0]}x{spec.resolution[1]}"
        print(
            f"[{spec.track}] {code:<5} | {spec.backbone:<38} | {spec.dataset:<38} ({res_str}) | "
            f"Epochs: {lo}-{hi} (Default: {spec.default_epochs})"
        )

    assert TRACK_VA_TASKS["V-A3"].learning_rates["Lion_Native_BF16"] == (8e-5, 3e-5)
    assert TRACK_VA_TASKS["V-A4"].learning_rates["Lion_Native_BF16"] == (8e-5, 3e-5)
    assert TRACK_VA_TASKS["V-A5"].learning_rates["Lion_Native_BF16"] == (5e-5, 3e-5)

    probe = _build_ci_vision_probe().to(dtype=torch.bfloat16)
    groups = split_vision_parameter_groups(probe, weight_decay=0.08)
    assert len(groups) == 2, "Expected 2 parameter groups (decayed and no-decay)."
    decayed_group, no_decay_group = groups[0], groups[1]
    assert decayed_group["weight_decay"] == 0.08
    assert no_decay_group["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decayed_group["params"])
    assert all(p.ndim <= 1 for p in no_decay_group["params"])

    class _ModernHybridProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(16, 48, bias=False)
            self.property_proj = nn.Linear(16, 16, bias=False)
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(16, 32, bias=False))
            self.grayscale_conv = nn.Conv2d(1, 16, kernel_size=1, bias=False)
            self.q_norm = nn.RMSNorm(16) if hasattr(nn, "RMSNorm") else nn.LayerNorm(16)
            self.grn_gamma = nn.Parameter(torch.zeros(1, 1, 1, 16))
            self.grn_beta = nn.Parameter(torch.zeros(1, 1, 1, 16))
            self.dyt_alpha = nn.Parameter(torch.tensor(0.5))
            self.ls1_gamma = nn.Parameter(torch.ones(1, 16))
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 16))
            self.register_tokens = nn.Parameter(torch.zeros(1, 4, 16))
            self.pos_embed = nn.Parameter(torch.zeros(1, 16, 16))
            self.A_log = nn.Parameter(torch.zeros(4, 8))
            self.D = nn.Parameter(torch.ones(4))
            self.dt_bias = nn.Parameter(torch.zeros(4))

    modern_probe = _ModernHybridProbe().to(dtype=torch.bfloat16)
    modern_groups = split_vision_parameter_groups(modern_probe, weight_decay=0.08)
    assert len(modern_groups) == 2
    decayed_ids = {id(p) for p in modern_groups[0]["params"]}
    assert decayed_ids == {
        id(modern_probe.qkv.weight),
        id(modern_probe.property_proj.weight),
        id(modern_probe.adaLN_modulation[1].weight),
        id(modern_probe.grayscale_conv.weight),
    }
    assert len(modern_groups[1]["params"]) == 11

    class _TiedLMProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Register lm_head before wte to verify weight tying with exclude_embeddings=True.
            self.lm_head = nn.Linear(16, 32, bias=False)
            self.wte = nn.Embedding(32, 16)
            self.lm_head.weight = self.wte.weight
            self.fc = nn.Linear(16, 16, bias=False)

    tied_probe = _TiedLMProbe().to(dtype=torch.bfloat16)
    tied_groups = split_vision_parameter_groups(tied_probe, weight_decay=0.08, exclude_embeddings=True)
    assert {id(p) for p in tied_groups[0]["params"]} == {id(tied_probe.fc.weight)}
    assert {id(p) for p in tied_groups[1]["params"]} == {id(tied_probe.wte.weight)}

    class _CustomProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(1, 16))

    class _NestedBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.custom_table = nn.Parameter(torch.zeros(4, 16))
            self.proj = _CustomProj()

        def no_weight_decay(self) -> set[str]:
            return {"custom_table"}

    class _DetectorWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = _NestedBackbone()

    det_probe = _DetectorWrapper().to(dtype=torch.bfloat16)
    det_groups = split_vision_parameter_groups(
        det_probe, weight_decay=0.08, extra_proj_types=(_CustomProj,)
    )
    assert {id(p) for p in det_groups[0]["params"]} == {id(det_probe.backbone.proj.weight)}
    assert {id(p) for p in det_groups[1]["params"]} == {id(det_probe.backbone.custom_table)}

    class _ParametrizedAndMHAProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wn_proj = nn.utils.parametrizations.weight_norm(nn.Linear(1, 16, bias=False))
            self.mha = nn.MultiheadAttention(16, 4, bias=False)

    pm_probe = _ParametrizedAndMHAProbe()
    pm_groups = split_vision_parameter_groups(pm_probe, weight_decay=0.08)
    pm_decayed = {id(p) for p in pm_groups[0]["params"]}
    assert id(pm_probe.mha.in_proj_weight) in pm_decayed
    wn_params: Any = pm_probe.wn_proj.parametrizations
    assert id(wn_params["weight"].original1) in pm_decayed

    sorted_labels = torch.arange(32, dtype=torch.long)
    dummy_ds = torch.utils.data.TensorDataset(sorted_labels)
    loader_ep0_a = build_veval_dataloader(dummy_ds, batch_size=8, epoch=0, seed=seed, is_train=True)
    loader_ep0_b = build_veval_dataloader(dummy_ds, batch_size=8, epoch=0, seed=seed, is_train=True)
    loader_ep1 = build_veval_dataloader(dummy_ds, batch_size=8, epoch=1, seed=seed, is_train=True)
    seq_ep0_a = torch.cat([b[0] for b in loader_ep0_a])
    seq_ep0_b = torch.cat([b[0] for b in loader_ep0_b])
    seq_ep1 = torch.cat([b[0] for b in loader_ep1])
    assert torch.equal(seq_ep0_a, seq_ep0_b), "Identical epoch+seed must yield identical batch order"
    assert not torch.equal(seq_ep0_a, sorted_labels), "Training loader must shuffle sequential blocks"
    assert not torch.equal(seq_ep0_a, seq_ep1), "Subsequent epochs must permute batch order"

    ddp_r0 = build_veval_dataloader(dummy_ds, batch_size=8, epoch=0, seed=seed, is_train=True, rank=0, world_size=2)
    ddp_r1 = build_veval_dataloader(dummy_ds, batch_size=8, epoch=0, seed=seed, is_train=True, rank=1, world_size=2)
    ids_r0 = set(torch.cat([b[0] for b in ddp_r0]).tolist())
    ids_r1 = set(torch.cat([b[0] for b in ddp_r1]).tolist())
    assert len(ids_r0) == 16 and len(ids_r1) == 16 and ids_r0.isdisjoint(ids_r1)
    assert ids_r0 | ids_r1 == set(range(32))

    # Verify V-A5 (SiT-S/2) defaults weight_decay to 0.0 across optimizer families.
    for sit_contender in ("LuminaV_Buffer2_Dual", "AdamW_Native_BF16", "AdamW_BF16_SR", "Lion_Native_BF16"):
        sit_probe = _build_ci_vision_probe().to(dtype=torch.bfloat16)
        sit_opt = build_veval_optimizer(sit_contender, sit_probe, lr=5e-4, track="V-A", task_code="V-A5")
        assert all(grp["weight_decay"] == 0.0 for grp in sit_opt.param_groups), (
            f"V-A5 must default to weight_decay=0.0 for {sit_contender}"
        )

    # Verify FP32MasterOptimizerWrapper state_dict master-weight persistence & GradScaler support.
    torch.manual_seed(seed)
    fp16_probe = _build_ci_vision_probe().to(dtype=torch.float16)
    master_opt = build_veval_optimizer("AdamW_FP32_Master", fp16_probe, lr=1e-3, track="V-A")
    assert isinstance(master_opt, FP32MasterOptimizerWrapper)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    x_fp16 = torch.randn(4, 3, 16, 16, dtype=torch.float16) * 0.05
    y_fp16 = torch.tensor([1, 5, 12, 99], dtype=torch.long)
    loss_s = F.cross_entropy(fp16_probe(x_fp16).float(), y_fp16)
    master_opt.zero_grad()
    scaler.scale(loss_s).backward()
    master_opt.sync_grads_to_master()
    scaler.unscale_(cast(Any, master_opt))
    scaler.step(cast(Any, master_opt))
    scaler.update()

    saved_state = master_opt.state_dict()
    assert "master_params" in saved_state and len(saved_state["master_params"]) > 0
    saved_master_0 = saved_state["master_params"][0].clone()
    with torch.no_grad():
        for p in fp16_probe.parameters():
            p.zero_()
    rebuilt_opt = build_veval_optimizer("AdamW_FP32_Master", fp16_probe, lr=1e-3, track="V-A")
    rebuilt_opt.load_state_dict(saved_state)
    assert rebuilt_opt.param_groups is rebuilt_opt.base_optimizer.param_groups
    assert rebuilt_opt.state is rebuilt_opt.base_optimizer.state
    for grp in rebuilt_opt.param_groups:
        grp["lr"] = 0.0
    assert rebuilt_opt.base_optimizer.param_groups[0]["lr"] == 0.0
    assert torch.equal(rebuilt_opt._model_to_master[0][1].cpu(), saved_master_0)
    assert torch.equal(
        next(fp16_probe.parameters()).cpu(), saved_master_0.to(dtype=torch.float16)
    )

    x_batch = torch.randn(4, 3, 16, 16, dtype=torch.bfloat16)
    y_batch = torch.tensor([1, 5, 12, 99], dtype=torch.long)

    print("-" * 76)
    for contender in VEVAL_CONTENDER_NAMES:
        torch.manual_seed(seed)
        model = _build_ci_vision_probe().to(dtype=torch.bfloat16)
        lr = TRACK_VA_TASKS["V-A1"].learning_rates[contender][0]
        opt = build_veval_optimizer(contender, model, lr=lr, track="V-A")

        prev_weights = {
            name: p.detach().clone() for name, p in model.named_parameters() if p.ndim >= 2
        }
        loss_val = 0.0
        for step_idx in range(1, 4):
            cur_lr = compute_cosine_lr_with_warmup(
                step=step_idx, total_steps=10, warmup_steps=2, base_lr=lr
            )
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            logits = model(x_batch)
            loss = F.cross_entropy(logits.float(), y_batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val = float(loss.item())

        r_min, r_max = compute_matrix_update_ratios(prev_weights, model)
        assert math.isfinite(loss_val), f"Non-finite loss for {contender}"
        assert r_max > 0.0, f"Zero update ratio for {contender}"
        print(
            f"Contender: {contender:<24} | Final Loss: {loss_val:.4f} | "
            f"R_{{t,l}} range: [{r_min:.3e}, {r_max:.3e}] | PASS"
        )

    baseline_bf16 = VEvalRunMetrics(
        contender="AdamW_Native_BF16",
        task_code="V-A1",
        passed_f1_f2=True,
        vram_opt_gb=0.10,
        opt_step_ms=4.20,
        val_loss=0.95,
        top1_acc=76.50,
    )
    ref_fp32 = VEvalRunMetrics(
        contender="AdamW_FP32_Master",
        task_code="V-A1",
        passed_f1_f2=True,
        vram_opt_gb=0.30,
        opt_step_ms=9.80,
        val_loss=0.91,
        top1_acc=77.40,
    )
    baseline_lion = VEvalRunMetrics(
        contender="Lion_Native_BF16",
        task_code="V-A1",
        passed_f1_f2=True,
        vram_opt_gb=0.05,
        opt_step_ms=3.60,
        val_loss=1.01,
        top1_acc=75.60,
    )
    cand_c1 = VEvalRunMetrics(
        contender="LuminaV_Buffer2_Dual",
        task_code="V-A1",
        passed_f1_f2=True,
        vram_opt_gb=0.10,
        opt_step_ms=4.10,
        val_loss=0.89,
        top1_acc=77.85,
    )
    cand_c2 = VEvalRunMetrics(
        contender="LuminaV_Buffer1_TDCLM",
        task_code="V-A1",
        passed_f1_f2=True,
        vram_opt_gb=0.05,
        opt_step_ms=3.40,
        val_loss=0.98,
        top1_acc=76.10,
    )
    verdict_c1 = evaluate_veval_pareto_verdict(cand_c1, baseline_bf16, ref_fp32)
    verdict_c2 = evaluate_veval_pareto_verdict(cand_c2, baseline_bf16, ref_fp32, baseline_lion)
    assert verdict_c1.passed and verdict_c2.passed

    bad_c2 = VEvalRunMetrics(
        contender="LuminaV_Buffer1_TDCLM",
        task_code="V-A4",
        passed_f1_f2=True,
        vram_opt_gb=0.05,
        opt_step_ms=3.40,
        val_loss=10.95,
        top1_acc=None,
    )
    assert not evaluate_veval_pareto_verdict(bad_c2, baseline_bf16, ref_fp32).passed

    # Verify multi-seed verdict (single_seed_ref, K>=5 Class I / K>=3 Class II, NaN/partial guards, FID, Class II mean + 2x).
    single_ref = evaluate_veval_multiseed_verdict([cand_c1], [baseline_bf16], [ref_fp32])
    assert single_ref.protocol_status == "single_seed_ref"
    assert single_ref.point_checks_passed is True
    assert single_ref.passed is False

    c1_seeds_5 = [
        VEvalRunMetrics("LuminaV_Buffer2_Dual", "V-A1", True, 0.10, 4.10, 0.90, 77.60, fid=5.2),
        VEvalRunMetrics("LuminaV_Buffer2_Dual", "V-A1", True, 0.10, 4.12, 0.89, 77.80, fid=5.1),
        VEvalRunMetrics("LuminaV_Buffer2_Dual", "V-A1", True, 0.10, 4.08, 0.91, 77.70, fid=5.3),
        VEvalRunMetrics("LuminaV_Buffer2_Dual", "V-A1", True, 0.10, 4.11, 0.90, 77.65, fid=5.2),
        VEvalRunMetrics("LuminaV_Buffer2_Dual", "V-A1", True, 0.10, 4.09, 0.90, 77.75, fid=5.1),
    ]
    bf16_seeds_5 = [
        VEvalRunMetrics("AdamW_Native_BF16", "V-A1", True, 0.10, 4.20, 0.95, 76.50, fid=5.4),
        VEvalRunMetrics("AdamW_Native_BF16", "V-A1", True, 0.10, 4.22, 0.94, 76.60, fid=5.3),
        VEvalRunMetrics("AdamW_Native_BF16", "V-A1", True, 0.10, 4.18, 0.96, 76.40, fid=5.5),
        VEvalRunMetrics("AdamW_Native_BF16", "V-A1", True, 0.10, 4.21, 0.95, 76.55, fid=5.4),
        VEvalRunMetrics("AdamW_Native_BF16", "V-A1", True, 0.10, 4.19, 0.95, 76.45, fid=5.3),
    ]
    fp32_seeds_5 = [ref_fp32] * 5

    # Class I formal non-inferiority requires K >= 5 (K = 3 is insufficient_seeds).
    underseeded_c1 = evaluate_veval_multiseed_verdict(c1_seeds_5[:3], bf16_seeds_5[:3], fp32_seeds_5[:3])
    assert underseeded_c1.protocol_status == "insufficient_seeds" and underseeded_c1.passed is False

    ms_c1 = evaluate_veval_multiseed_verdict(c1_seeds_5, bf16_seeds_5, fp32_seeds_5)
    assert ms_c1.protocol_status == "evaluated" and ms_c1.passed is True

    nan_seeds = [
        VEvalRunMetrics("LuminaV_Buffer2_Dual", "V-A1", True, 0.10, 4.10, float("nan"), 77.60, fid=5.2),
        *c1_seeds_5[1:],
    ]
    assert not evaluate_veval_multiseed_verdict(nan_seeds, bf16_seeds_5, fp32_seeds_5).passed

    partial_seeds = [
        *c1_seeds_5[:4],
        VEvalRunMetrics("LuminaV_Buffer2_Dual", "V-A1", True, 0.10, 4.09, 0.90, None, fid=5.1),
    ]
    partial_rejected = False
    try:
        evaluate_veval_multiseed_verdict(partial_seeds, bf16_seeds_5, fp32_seeds_5)
    except ValueError:
        partial_rejected = True
    assert partial_rejected, "Partially missing paired metric must raise ValueError"

    # Class II requires K >= 3 and checks conjunctive cross-seed mean + 2x worst-seed guard.
    bf16_nofid_3 = [
        VEvalRunMetrics("AdamW_Native_BF16", "V-A1", True, 0.10, 4.20, 0.95, 76.50),
        VEvalRunMetrics("AdamW_Native_BF16", "V-A1", True, 0.10, 4.22, 0.94, 76.60),
        VEvalRunMetrics("AdamW_Native_BF16", "V-A1", True, 0.10, 4.18, 0.96, 76.40),
    ]
    c2_two = evaluate_veval_multiseed_verdict([cand_c2, cand_c2], bf16_nofid_3[:2], fp32_seeds_5[:2])
    assert c2_two.protocol_status == "insufficient_seeds" and c2_two.passed is False

    c2_pass_3 = [
        VEvalRunMetrics("LuminaV_Buffer1_TDCLM", "V-A1", True, 0.05, 3.40, 1.00, 76.00),
        VEvalRunMetrics("LuminaV_Buffer1_TDCLM", "V-A1", True, 0.05, 3.40, 1.00, 75.60),
        VEvalRunMetrics("LuminaV_Buffer1_TDCLM", "V-A1", True, 0.05, 3.40, 1.00, 74.90),
    ]
    ms_c2_pass = evaluate_veval_multiseed_verdict(c2_pass_3, bf16_nofid_3, fp32_seeds_5[:3])
    assert ms_c2_pass.protocol_status == "evaluated" and ms_c2_pass.passed is True

    # Class II 2x worst-seed guard: mean delta Top-1 = -0.33 pp, but seed 2 = -3.2 pp (< -3.0 pp).
    c2_bad_seed = [
        VEvalRunMetrics("LuminaV_Buffer1_TDCLM", "V-A1", True, 0.05, 3.40, 0.96, 77.50),
        VEvalRunMetrics("LuminaV_Buffer1_TDCLM", "V-A1", True, 0.05, 3.40, 0.96, 77.80),
        VEvalRunMetrics("LuminaV_Buffer1_TDCLM", "V-A1", True, 0.05, 3.40, 1.05, 73.20),
    ]
    ms_c2_fail = evaluate_veval_multiseed_verdict(c2_bad_seed, bf16_nofid_3, fp32_seeds_5[:3])
    assert ms_c2_fail.worst_seed_guard_passed is False and ms_c2_fail.passed is False

    print("-" * 76)
    print(f"Acceptance Check -> {verdict_c1.contender}: {verdict_c1.summary}")
    print(
        f"Acceptance Check -> {verdict_c2.contender}: {verdict_c2.summary} "
        f"(VRAM vs BF16: {verdict_c2.delta_vram_opt_pct_vs_bf16:.1f}%, "
        f"vs FP32 Master: {verdict_c2.delta_vram_opt_pct_vs_fp32:.1f}%, "
        f"Top-1 vs Lion BF16: +{verdict_c2.delta_top1_acc_vs_lion_bf16:.2f}%)"
    )
    print(f"Multi-Seed Check -> {ms_c1.contender}: {ms_c1.summary}")
    print("LSE-Methodology v2.0.0 Vision (V-Eval) CI Verification : PASSED")
    return True


def test_veval_protocol_and_contenders() -> None:
    assert verify_veval_architecture() is True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LSE-Methodology v2.0.0 Vision Evaluation (V-Eval)"
    )
    parser.add_argument(
        "--track",
        choices=("va", "vb", "all"),
        default="all",
        help="Select V-Eval evaluation track (va: From-Scratch, vb: Downstream Fine-Tuning, all: Both).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Optional specific task code (e.g., V-A1, V-A2, V-A3, V-A4, V-A5, V-B1, V-B2).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch count override within the task's permitted epoch range.",
    )
    parser.add_argument(
        "--verify-architecture",
        action="store_true",
        help="Run deterministic CI verification of all 10 contenders, parameter grouping, and acceptance rules.",
    )
    args = parser.parse_args()

    if args.task is not None and args.epochs is not None:
        all_tasks = {**TRACK_VA_TASKS, **TRACK_VB_TASKS}
        task_key = args.task.upper()
        if task_key not in all_tasks:
            raise SystemExit(f"Unknown V-Eval task code: {args.task}")
        all_tasks[task_key].validate_epochs(args.epochs)

    if not verify_veval_architecture():
        sys.exit(1)


if __name__ == "__main__":
    main()
