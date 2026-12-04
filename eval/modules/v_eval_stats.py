from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import List, Optional, Sequence


# Tabulated Student-t critical values for df = 1..30 (6-decimal values via numerical CDF inversion).
_T95_TABLE: tuple[float, ...] = (
    6.313752,
    2.919986,
    2.353363,
    2.131847,
    2.015048,
    1.943180,
    1.894579,
    1.859548,
    1.833113,
    1.812461,
    1.795885,
    1.782288,
    1.770933,
    1.761310,
    1.753050,
    1.745884,
    1.739607,
    1.734064,
    1.729133,
    1.724718,
    1.720743,
    1.717144,
    1.713872,
    1.710882,
    1.708141,
    1.705618,
    1.703288,
    1.701131,
    1.699127,
    1.697261,
)

_T975_TABLE: tuple[float, ...] = (
    12.706205,
    4.302653,
    3.182446,
    2.776445,
    2.570582,
    2.446912,
    2.364624,
    2.306004,
    2.262157,
    2.228139,
    2.200985,
    2.178813,
    2.160369,
    2.144787,
    2.131450,
    2.119905,
    2.109816,
    2.100922,
    2.093024,
    2.085963,
    2.079614,
    2.073873,
    2.068658,
    2.063899,
    2.059539,
    2.055529,
    2.051831,
    2.048407,
    2.045230,
    2.042272,
)


def student_t_critical(prob: float, df: int) -> float:
    """
    Returns Student-t critical quantile t_{prob, df} for prob in {0.95, 0.975}.
    Uses a 6-decimal lookup table for df in [1, 30] and a 4th-order Cornish-Fisher
    expansion for df > 30 (expansion max absolute error < 3e-8).
    """
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}.")
    if abs(prob - 0.95) < 1e-9:
        if df <= len(_T95_TABLE):
            return _T95_TABLE[df - 1]
        z = 1.6448536269514722
    elif abs(prob - 0.975) < 1e-9:
        if df <= len(_T975_TABLE):
            return _T975_TABLE[df - 1]
        z = 1.9599639845400540
    else:
        raise ValueError(f"Unsupported Student-t probability {prob}; expected 0.95 or 0.975.")

    z2 = z * z
    g1 = (z2 * z + z) / 4.0
    g2 = (5.0 * (z2**2) * z + 16.0 * z2 * z + 3.0 * z) / 96.0
    g3 = (3.0 * (z2**3) * z + 19.0 * (z2**2) * z + 17.0 * z2 * z - 15.0 * z) / 384.0
    g4 = (
        79.0 * (z2**4) * z
        + 776.0 * (z2**3) * z
        + 1482.0 * (z2**2) * z
        - 1920.0 * z2 * z
        - 945.0 * z
    ) / 92160.0
    inv_df = 1.0 / float(df)
    return z + g1 * inv_df + g2 * (inv_df**2) + g3 * (inv_df**3) + g4 * (inv_df**4)


@dataclass
class VEvalRunMetrics:
    contender: str
    task_code: str
    passed_f1_f2: bool
    vram_opt_gb: float
    opt_step_ms: float
    val_loss: float
    top1_acc: Optional[float] = None
    map_50_95: Optional[float] = None
    flow_mse_loss: Optional[float] = None
    fid: Optional[float] = None


@dataclass
class VEvalParetoVerdict:
    contender: str
    tier_class: str
    passed: bool
    delta_vram_opt_pct_vs_bf16: float
    delta_vram_opt_pct_vs_fp32: float
    delta_val_loss: float
    delta_top1_acc: Optional[float]
    delta_map_50_95: Optional[float]
    delta_flow_mse: Optional[float]
    summary: str
    delta_vram_opt_pct_vs_lion_bf16: Optional[float] = None
    delta_val_loss_vs_lion_bf16: Optional[float] = None
    delta_top1_acc_vs_lion_bf16: Optional[float] = None
    delta_fid: Optional[float] = None


@dataclass(frozen=True)
class VEvalPairedCI:
    n_seeds: int
    mean: float
    std: float
    ci90_lo: float
    ci90_hi: float
    ci95_lo: float
    ci95_hi: float
    min_delta: float
    max_delta: float


@dataclass
class VEvalMultiSeedVerdict:
    contender: str
    tier_class: str
    n_seeds: int
    protocol_status: str
    passed: bool
    point_checks_passed: bool
    worst_seed_guard_passed: bool
    delta_vram_opt_pct_vs_bf16: float
    delta_vram_opt_pct_vs_fp32: float
    delta_val_loss: VEvalPairedCI
    delta_top1_acc: Optional[VEvalPairedCI]
    delta_map_50_95: Optional[VEvalPairedCI]
    delta_flow_mse: Optional[VEvalPairedCI]
    summary: str
    delta_vram_opt_pct_vs_lion_bf16: Optional[float] = None
    delta_val_loss_vs_lion_bf16: Optional[VEvalPairedCI] = None
    delta_top1_acc_vs_lion_bf16: Optional[VEvalPairedCI] = None
    delta_fid: Optional[VEvalPairedCI] = None


def compute_paired_ci(deltas: Sequence[float]) -> VEvalPairedCI:
    """
    Computes paired-seed mean, sample std (ddof=1), two-sided 90% CI (one-sided 95%
    non-inferiority bounds using t_{0.95, K-1}), and two-sided 95% CI (t_{0.975, K-1}).
    """
    if not deltas:
        raise ValueError("Paired deltas sequence must be non-empty.")
    vals = [float(x) for x in deltas]
    k = len(vals)
    mean_v = sum(vals) / float(k)
    has_nan = any(math.isnan(x) for x in vals)
    min_v = float("nan") if has_nan else min(vals)
    max_v = float("nan") if has_nan else max(vals)
    if k == 1:
        return VEvalPairedCI(
            n_seeds=1,
            mean=mean_v,
            std=0.0,
            ci90_lo=mean_v,
            ci90_hi=mean_v,
            ci95_lo=mean_v,
            ci95_hi=mean_v,
            min_delta=min_v,
            max_delta=max_v,
        )
    var = sum((x - mean_v) ** 2 for x in vals) / float(k - 1)
    std_v = math.sqrt(var)
    se = std_v / math.sqrt(float(k))
    hw90 = student_t_critical(0.95, k - 1) * se
    hw95 = student_t_critical(0.975, k - 1) * se
    return VEvalPairedCI(
        n_seeds=k,
        mean=mean_v,
        std=std_v,
        ci90_lo=mean_v - hw90,
        ci90_hi=mean_v + hw90,
        ci95_lo=mean_v - hw95,
        ci95_hi=mean_v + hw95,
        min_delta=min_v,
        max_delta=max_v,
    )


def _is_class_i_contender(contender_name: str) -> bool:
    return (
        ("Buffer2" in contender_name)
        or ("T2" in contender_name)
        or ("AdamW" in contender_name)
        or ("FP32_Master" in contender_name)
    )


def evaluate_veval_pareto_verdict(
    candidate: VEvalRunMetrics,
    baseline_adamw_bf16: VEvalRunMetrics,
    reference_adamw_fp32: Optional[VEvalRunMetrics] = None,
    baseline_lion_bf16: Optional[VEvalRunMetrics] = None,
) -> VEvalParetoVerdict:
    """
    Evaluates single-run Two-Class Acceptance for LSE-Methodology P8 (V-Eval) against
    AdamW_Native_BF16, AdamW_FP32_Master, and (for Class II <= 2.5 B/p candidates)
    Lion_Native_BF16. When reference_adamw_fp32 is omitted, falls back to theoretical
    state-footprint ratios (-66.67% for 4 vs 12 B/p, -83.33% for 2 vs 12 B/p).
    For multi-seed CI_{90%} non-inferiority claims, use evaluate_veval_multiseed_verdict.
    """
    is_class_i = _is_class_i_contender(candidate.contender)
    bf16_vram = max(baseline_adamw_bf16.vram_opt_gb, 1e-9)
    delta_vram_bf16_pct = 100.0 * (candidate.vram_opt_gb - bf16_vram) / bf16_vram
    if reference_adamw_fp32 is not None and reference_adamw_fp32.vram_opt_gb > 1e-9:
        fp32_vram = reference_adamw_fp32.vram_opt_gb
        delta_vram_fp32_pct = 100.0 * (candidate.vram_opt_gb - fp32_vram) / fp32_vram
    else:
        delta_vram_fp32_pct = -66.6667 if is_class_i else -83.3333

    delta_vram_lion_pct: Optional[float] = None
    delta_loss_lion: Optional[float] = None
    delta_acc_lion: Optional[float] = None
    if baseline_lion_bf16 is not None:
        lion_vram = max(baseline_lion_bf16.vram_opt_gb, 1e-9)
        delta_vram_lion_pct = 100.0 * (candidate.vram_opt_gb - lion_vram) / lion_vram
        delta_loss_lion = candidate.val_loss - baseline_lion_bf16.val_loss
        if candidate.top1_acc is not None and baseline_lion_bf16.top1_acc is not None:
            delta_acc_lion = candidate.top1_acc - baseline_lion_bf16.top1_acc

    delta_loss = candidate.val_loss - baseline_adamw_bf16.val_loss
    loss_finite = math.isfinite(candidate.val_loss) and math.isfinite(baseline_adamw_bf16.val_loss)
    delta_acc = (
        candidate.top1_acc - baseline_adamw_bf16.top1_acc
        if (candidate.top1_acc is not None and baseline_adamw_bf16.top1_acc is not None)
        else None
    )
    delta_map = (
        candidate.map_50_95 - baseline_adamw_bf16.map_50_95
        if (candidate.map_50_95 is not None and baseline_adamw_bf16.map_50_95 is not None)
        else None
    )
    delta_fm = (
        candidate.flow_mse_loss - baseline_adamw_bf16.flow_mse_loss
        if (candidate.flow_mse_loss is not None and baseline_adamw_bf16.flow_mse_loss is not None)
        else None
    )
    delta_fid = (
        candidate.fid - baseline_adamw_bf16.fid
        if (candidate.fid is not None and baseline_adamw_bf16.fid is not None)
        else None
    )

    if is_class_i:
        tier = "Class I (Dual-Buffer / Full-State)"
        vram_ok = (candidate.vram_opt_gb - baseline_adamw_bf16.vram_opt_gb) <= 1e-4
        latency_ok = candidate.opt_step_ms <= (1.15 * baseline_adamw_bf16.opt_step_ms)
        qual_checks: List[bool] = [loss_finite]
        if delta_acc is not None:
            qual_checks.append(math.isfinite(delta_acc) and delta_acc >= -0.2)
        if delta_map is not None:
            qual_checks.append(math.isfinite(delta_map) and delta_map >= -0.2)
        if delta_fm is not None:
            qual_checks.append(math.isfinite(delta_fm) and delta_fm <= 0.002)
        if delta_fid is not None:
            qual_checks.append(math.isfinite(delta_fid) and delta_fid <= 0.5)
        if len(qual_checks) == 1:
            qual_checks.append(delta_loss <= 0.01)
        passed = bool(candidate.passed_f1_f2 and vram_ok and latency_ok and all(qual_checks))
        status_str = "PASSED (Class I)" if passed else "FAILED (Class I)"
    else:
        tier = "Class II (Single-Buffer / Compressed-State)"
        vram_ok = (delta_vram_bf16_pct <= -35.0) and (delta_vram_fp32_pct <= -70.0)
        if delta_vram_lion_pct is not None:
            vram_ok = vram_ok and (delta_vram_lion_pct <= 25.0)
        latency_ok = candidate.opt_step_ms <= (1.15 * baseline_adamw_bf16.opt_step_ms)
        if reference_adamw_fp32 is not None:
            latency_ok = latency_ok and (candidate.opt_step_ms < reference_adamw_fp32.opt_step_ms)
        qual_checks = [loss_finite and delta_loss <= 0.25]
        if delta_acc is not None:
            qual_checks.append(math.isfinite(delta_acc) and delta_acc >= -1.5)
        if delta_map is not None:
            qual_checks.append(math.isfinite(delta_map) and delta_map >= -1.0)
        if delta_fm is not None:
            qual_checks.append(math.isfinite(delta_fm) and delta_fm <= 0.02)
        if delta_fid is not None:
            qual_checks.append(math.isfinite(delta_fid) and delta_fid <= 2.0)
        lion_qual_ok = True
        if baseline_lion_bf16 is not None:
            lion_checks: List[bool] = []
            if delta_loss_lion is not None:
                lion_checks.append(math.isfinite(delta_loss_lion) and delta_loss_lion <= 0.05)
            if delta_acc_lion is not None:
                lion_checks.append(math.isfinite(delta_acc_lion) and delta_acc_lion >= -0.5)
            lion_qual_ok = all(lion_checks) if lion_checks else True
        passed = bool(
            candidate.passed_f1_f2
            and vram_ok
            and latency_ok
            and all(qual_checks)
            and lion_qual_ok
        )
        status_str = "PASSED (Class II)" if passed else "FAILED (Class II)"

    return VEvalParetoVerdict(
        contender=candidate.contender,
        tier_class=tier,
        passed=passed,
        delta_vram_opt_pct_vs_bf16=delta_vram_bf16_pct,
        delta_vram_opt_pct_vs_fp32=delta_vram_fp32_pct,
        delta_val_loss=delta_loss,
        delta_top1_acc=delta_acc,
        delta_map_50_95=delta_map,
        delta_flow_mse=delta_fm,
        summary=status_str,
        delta_vram_opt_pct_vs_lion_bf16=delta_vram_lion_pct,
        delta_val_loss_vs_lion_bf16=delta_loss_lion,
        delta_top1_acc_vs_lion_bf16=delta_acc_lion,
        delta_fid=delta_fid,
    )


def _paired_optional_ci(
    cands: Sequence[VEvalRunMetrics],
    bases: Sequence[VEvalRunMetrics],
    attr: str,
) -> Optional[VEvalPairedCI]:
    pairs = [(getattr(c, attr), getattr(b, attr)) for c, b in zip(cands, bases)]
    if all(cv is None and bv is None for cv, bv in pairs):
        return None
    if any(cv is None or bv is None for cv, bv in pairs):
        raise ValueError(
            f"Partially missing paired metric '{attr}' across seeds; "
            "all seeds must either report this metric or omit it together."
        )
    deltas = [float(cv) - float(bv) for cv, bv in pairs]
    return compute_paired_ci(deltas)


def evaluate_veval_multiseed_verdict(
    candidates: Sequence[VEvalRunMetrics],
    baselines_adamw_bf16: Sequence[VEvalRunMetrics],
    references_adamw_fp32: Optional[Sequence[VEvalRunMetrics]] = None,
    baselines_lion_bf16: Optional[Sequence[VEvalRunMetrics]] = None,
) -> VEvalMultiSeedVerdict:
    """
    Evaluates LSE-Methodology v2.0.0 multi-seed Two-Class Acceptance:
    - Class I (> 2.5 B/p): paired Student-t one-sided 95% non-inferiority bounds
      (CI_{90%, lo/hi}); requires K >= 5 seeds for formal -0.2 pp non-inferiority.
    - Class II (<= 2.5 B/p): conjunctive cross-seed mean bounds plus the 2x worst-seed
      stability guard; requires K >= 3 seeds.
    Single-seed inputs (K == 1) receive protocol_status="single_seed_ref" (passed=False)
    and under-seeded inputs (K < min_seeds) receive "insufficient_seeds" (passed=False).
    """
    k = len(candidates)
    if k == 0 or len(baselines_adamw_bf16) != k:
        raise ValueError("candidates and baselines_adamw_bf16 must have equal non-zero length.")
    if references_adamw_fp32 is not None and len(references_adamw_fp32) != k:
        raise ValueError("references_adamw_fp32 length must match candidates.")
    if baselines_lion_bf16 is not None and len(baselines_lion_bf16) != k:
        raise ValueError("baselines_lion_bf16 length must match candidates.")

    contender_name = candidates[0].contender
    is_class_i = _is_class_i_contender(contender_name)
    all_f1_f2 = all(c.passed_f1_f2 for c in candidates)
    all_loss_finite = all(
        math.isfinite(c.val_loss) and math.isfinite(b.val_loss)
        for c, b in zip(candidates, baselines_adamw_bf16)
    )

    all_vram_finite = all(
        math.isfinite(c.vram_opt_gb) and math.isfinite(b.vram_opt_gb)
        for c, b in zip(candidates, baselines_adamw_bf16)
    ) and (
        references_adamw_fp32 is None or all(math.isfinite(r.vram_opt_gb) for r in references_adamw_fp32)
    ) and (
        baselines_lion_bf16 is None or all(math.isfinite(b.vram_opt_gb) for b in baselines_lion_bf16)
    )
    all_step_finite = all(
        math.isfinite(c.opt_step_ms) and math.isfinite(b.opt_step_ms)
        for c, b in zip(candidates, baselines_adamw_bf16)
    ) and (
        references_adamw_fp32 is None or all(math.isfinite(r.opt_step_ms) for r in references_adamw_fp32)
    )

    cand_vram = statistics.median(c.vram_opt_gb for c in candidates) if all_vram_finite else float("nan")
    bf16_vram = max(statistics.median(b.vram_opt_gb for b in baselines_adamw_bf16), 1e-9) if all_vram_finite else float("nan")
    delta_vram_bf16_pct = 100.0 * (cand_vram - bf16_vram) / bf16_vram

    cand_step_ms = statistics.median(c.opt_step_ms for c in candidates) if all_step_finite else float("nan")
    bf16_step_ms = statistics.median(b.opt_step_ms for b in baselines_adamw_bf16) if all_step_finite else float("nan")

    fp32_step_ms: Optional[float] = None
    if references_adamw_fp32 is not None:
        fp32_vram = statistics.median(r.vram_opt_gb for r in references_adamw_fp32)
        fp32_step_ms = statistics.median(r.opt_step_ms for r in references_adamw_fp32)
        if fp32_vram > 1e-9:
            delta_vram_fp32_pct = 100.0 * (cand_vram - fp32_vram) / fp32_vram
        else:
            delta_vram_fp32_pct = -66.6667 if is_class_i else -83.3333
    else:
        delta_vram_fp32_pct = -66.6667 if is_class_i else -83.3333

    delta_loss_ci = compute_paired_ci(
        [c.val_loss - b.val_loss for c, b in zip(candidates, baselines_adamw_bf16)]
    )
    delta_acc_ci = _paired_optional_ci(candidates, baselines_adamw_bf16, "top1_acc")
    delta_map_ci = _paired_optional_ci(candidates, baselines_adamw_bf16, "map_50_95")
    delta_fm_ci = _paired_optional_ci(candidates, baselines_adamw_bf16, "flow_mse_loss")
    delta_fid_ci = _paired_optional_ci(candidates, baselines_adamw_bf16, "fid")

    delta_vram_lion_pct: Optional[float] = None
    delta_loss_lion_ci: Optional[VEvalPairedCI] = None
    delta_acc_lion_ci: Optional[VEvalPairedCI] = None
    if baselines_lion_bf16 is not None:
        lion_vram = max(statistics.median(b.vram_opt_gb for b in baselines_lion_bf16), 1e-9)
        delta_vram_lion_pct = 100.0 * (cand_vram - lion_vram) / lion_vram
        delta_loss_lion_ci = compute_paired_ci(
            [c.val_loss - b.val_loss for c, b in zip(candidates, baselines_lion_bf16)]
        )
        delta_acc_lion_ci = _paired_optional_ci(candidates, baselines_lion_bf16, "top1_acc")

    worst_seed_ok = True
    min_seeds = 5 if is_class_i else 3
    if is_class_i:
        tier = "Class I (Dual-Buffer / Full-State)"
        vram_ok = all_vram_finite and (cand_vram - bf16_vram) <= 1e-4
        latency_ok = all_step_finite and cand_step_ms <= (1.15 * bf16_step_ms)
        qual_checks: List[bool] = [all_loss_finite]
        if delta_acc_ci is not None:
            qual_checks.append(math.isfinite(delta_acc_ci.ci90_lo) and delta_acc_ci.ci90_lo >= -0.2)
        if delta_map_ci is not None:
            qual_checks.append(math.isfinite(delta_map_ci.ci90_lo) and delta_map_ci.ci90_lo >= -0.2)
        if delta_fm_ci is not None:
            qual_checks.append(math.isfinite(delta_fm_ci.ci90_hi) and delta_fm_ci.ci90_hi <= 0.002)
        if delta_fid_ci is not None:
            qual_checks.append(math.isfinite(delta_fid_ci.ci90_hi) and delta_fid_ci.ci90_hi <= 0.5)
        if len(qual_checks) == 1:
            qual_checks.append(math.isfinite(delta_loss_ci.ci90_hi) and delta_loss_ci.ci90_hi <= 0.01)
        criteria_ok = bool(all_f1_f2 and vram_ok and latency_ok and all(qual_checks))
    else:
        tier = "Class II (Single-Buffer / Compressed-State)"
        vram_ok = all_vram_finite and (delta_vram_bf16_pct <= -35.0) and (delta_vram_fp32_pct <= -70.0)
        if delta_vram_lion_pct is not None:
            vram_ok = vram_ok and (delta_vram_lion_pct <= 25.0)
        latency_ok = all_step_finite and cand_step_ms <= (1.15 * bf16_step_ms)
        if fp32_step_ms is not None:
            latency_ok = latency_ok and (cand_step_ms < fp32_step_ms)

        # PDF Sec. 10.3: Class II uses conjunctive cross-seed means plus the 2x worst-seed guard.
        qual_checks = [all_loss_finite and math.isfinite(delta_loss_ci.mean) and delta_loss_ci.mean <= 0.25]
        worst_checks: List[bool] = [all_loss_finite and delta_loss_ci.max_delta <= 0.50]
        if delta_acc_ci is not None:
            qual_checks.append(math.isfinite(delta_acc_ci.mean) and delta_acc_ci.mean >= -1.5)
            worst_checks.append(math.isfinite(delta_acc_ci.min_delta) and delta_acc_ci.min_delta >= -3.0)
        if delta_map_ci is not None:
            qual_checks.append(math.isfinite(delta_map_ci.mean) and delta_map_ci.mean >= -1.0)
            worst_checks.append(math.isfinite(delta_map_ci.min_delta) and delta_map_ci.min_delta >= -2.0)
        if delta_fm_ci is not None:
            qual_checks.append(math.isfinite(delta_fm_ci.mean) and delta_fm_ci.mean <= 0.02)
            worst_checks.append(math.isfinite(delta_fm_ci.max_delta) and delta_fm_ci.max_delta <= 0.04)
        if delta_fid_ci is not None:
            qual_checks.append(math.isfinite(delta_fid_ci.mean) and delta_fid_ci.mean <= 2.0)
            worst_checks.append(math.isfinite(delta_fid_ci.max_delta) and delta_fid_ci.max_delta <= 4.0)
        worst_seed_ok = all(worst_checks)

        lion_qual_ok = True
        if baselines_lion_bf16 is not None:
            lion_checks: List[bool] = []
            if delta_loss_lion_ci is not None:
                lion_checks.append(
                    math.isfinite(delta_loss_lion_ci.mean) and delta_loss_lion_ci.mean <= 0.05
                )
            if delta_acc_lion_ci is not None:
                lion_checks.append(
                    math.isfinite(delta_acc_lion_ci.mean) and delta_acc_lion_ci.mean >= -0.5
                )
            lion_qual_ok = all(lion_checks) if lion_checks else True

        criteria_ok = bool(
            all_f1_f2
            and vram_ok
            and latency_ok
            and all(qual_checks)
            and worst_seed_ok
            and lion_qual_ok
        )

    if k == 1:
        protocol_status = "single_seed_ref"
        passed = False
        summary = f"SINGLE_SEED_REF ({tier}; point_checks={'PASS' if criteria_ok else 'FAIL'})"
    elif k < min_seeds:
        protocol_status = "insufficient_seeds"
        passed = False
        summary = f"INSUFFICIENT_SEEDS ({tier}, K={k}; requires K>={min_seeds})"
    else:
        protocol_status = "evaluated"
        passed = criteria_ok
        summary = f"{'PASSED' if passed else 'FAILED'} ({tier}, K={k})"

    return VEvalMultiSeedVerdict(
        contender=contender_name,
        tier_class=tier,
        n_seeds=k,
        protocol_status=protocol_status,
        passed=passed,
        point_checks_passed=criteria_ok,
        worst_seed_guard_passed=worst_seed_ok,
        delta_vram_opt_pct_vs_bf16=delta_vram_bf16_pct,
        delta_vram_opt_pct_vs_fp32=delta_vram_fp32_pct,
        delta_val_loss=delta_loss_ci,
        delta_top1_acc=delta_acc_ci,
        delta_map_50_95=delta_map_ci,
        delta_flow_mse=delta_fm_ci,
        summary=summary,
        delta_vram_opt_pct_vs_lion_bf16=delta_vram_lion_pct,
        delta_val_loss_vs_lion_bf16=delta_loss_lion_ci,
        delta_top1_acc_vs_lion_bf16=delta_acc_lion_ci,
        delta_fid=delta_fid_ci,
    )
