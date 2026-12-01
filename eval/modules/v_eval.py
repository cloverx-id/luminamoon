from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .v_eval_optimizers import (
    FP32MasterOptimizerWrapper as FP32MasterOptimizerWrapper,
    SimpleLion as SimpleLion,
    VEVAL_CONTENDER_NAMES as VEVAL_CONTENDER_NAMES,
    VISION_NO_DECAY_KEYWORDS as VISION_NO_DECAY_KEYWORDS,
    VISION_NORM_MODULE_TYPES as VISION_NORM_MODULE_TYPES,
    _CUSTOM_NORM_CLASS_NAMES as _CUSTOM_NORM_CLASS_NAMES,
    _CUSTOM_NORM_CLASS_SUFFIXES as _CUSTOM_NORM_CLASS_SUFFIXES,
    build_veval_optimizer as build_veval_optimizer,
    split_parameter_groups as split_parameter_groups,
    split_vision_parameter_groups as split_vision_parameter_groups,
)


def load_official_veval_model(task_code: str, num_classes: Optional[int] = None) -> nn.Module:
    """
    Loads the official upstream Vision model from standard libraries
    (timm, torchvision, transformers, or facebookresearch/SiT).
    """
    code = task_code.upper()
    if code == "V-A1":
        import timm

        model = timm.create_model("resnet50", pretrained=False, num_classes=num_classes or 100)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return model
    if code == "V-A2":
        import timm

        return timm.create_model("nf_resnet50", pretrained=False, num_classes=num_classes or 10)
    if code == "V-A3":
        import timm

        return timm.create_model("convnextv2_tiny", pretrained=False, num_classes=num_classes or 100)
    if code == "V-A4":
        import timm

        return timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            img_size=128,
            patch_size=8,
            num_classes=num_classes or 100,
        )
    if code == "V-A5":
        from models import SiT_models  # type: ignore[import-not-found]

        return SiT_models["SiT-S/2"](input_size=32, num_classes=num_classes or 10)
    if code == "V-B1":
        from transformers import AutoModelForObjectDetection  # type: ignore[import-not-found]

        return AutoModelForObjectDetection.from_pretrained(
            "PekingU/rtdetr_r18vd",
            num_labels=num_classes or 5,
            ignore_mismatched_sizes=True,
        )
    if code == "V-B2":
        import timm

        return timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=num_classes or 37)
    raise ValueError(f"Unknown V-Eval task code: {task_code}")


def build_veval_dataloader(
    dataset: Any,
    batch_size: int = 256,
    epoch: int = 0,
    seed: int = 42,
    is_train: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    prefetch_factor: int = 4,
) -> torch.utils.data.DataLoader:
    """
    Constructs a deterministic LSE-Methodology DataLoader with per-epoch global shuffling
    (seeded by seed + epoch) to eliminate sequential class/domain block bias while
    keeping identical mini-batch ordering across all optimizer contenders.
    """
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch))
    loader_kwargs: Dict[str, Any] = dict(
        dataset=dataset,
        batch_size=int(batch_size),
        shuffle=bool(is_train),
        drop_last=bool(is_train),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory and torch.cuda.is_available()),
        generator=generator,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return torch.utils.data.DataLoader(**loader_kwargs)


@dataclass(frozen=True)
class VEvalTaskSpec:
    code: str
    track: str
    backbone: str
    upstream_api: str
    paradigm: str
    dataset: str
    resolution: Tuple[int, int]
    batch_size: int
    epoch_range: Tuple[int, int]
    default_epochs: int
    default_steps: int
    warmup_epochs: int
    eval_interval_epochs: int
    learning_rates: Dict[str, Tuple[float, ...]]
    primary_metrics: Tuple[str, ...]

    def validate_epochs(self, epochs: int) -> None:
        lo, hi = self.epoch_range
        if not (lo <= epochs <= hi):
            raise ValueError(
                f"Epoch count {epochs} for {self.code} ({self.backbone}) must lie within "
                f"permitted range [{lo}, {hi}] (default={self.default_epochs})."
            )

    def scaled_warmup_epochs(self, epochs: int) -> int:
        self.validate_epochs(epochs)
        ratio = self.warmup_epochs / float(self.default_epochs)
        return max(1, int(round(epochs * ratio)))


TRACK_VA_TASKS: Dict[str, VEvalTaskSpec] = {
    "V-A1": VEvalTaskSpec(
        code="V-A1",
        track="V-A",
        backbone="ResNet-50 (CIFAR 3x3 stem, ~23.7M)",
        upstream_api='timm.create_model("resnet50", pretrained=False, num_classes=100)',
        paradigm="Residual CNN (BatchNorm2d + ReLU)",
        dataset="CIFAR-100",
        resolution=(32, 32),
        batch_size=256,
        epoch_range=(50, 150),
        default_epochs=100,
        default_steps=19500,
        warmup_epochs=5,
        eval_interval_epochs=10,
        learning_rates={
            "LuminaV_Buffer2_Dual": (8e-4, 3e-4),
            "LuminaV_Buffer1_TDCLM": (8e-4, 3e-4),
            "LuminaV_T2_Triangle": (8e-4, 3e-4),
            "LuminaV_T1_Triangle": (8e-4, 3e-4),
            "AdamW_Native_BF16": (1e-3, 3e-4),
            "AdamW_FP32_Master": (1e-3, 3e-4),
            "Lion_Native_BF16": (1e-4, 3e-5),
            "Lion_FP32_Master": (1e-4, 3e-5),
        },
        primary_metrics=("Top-1 Val Acc (%)", "Top-5 Val Acc (%)", "Val Loss", "R_{t,l}"),
    ),
    "V-A2": VEvalTaskSpec(
        code="V-A2",
        track="V-A",
        backbone="NF-ResNet-50 (Norm-Free, ~25.6M)",
        upstream_api='timm.create_model("nf_resnet50", pretrained=False, num_classes=10)',
        paradigm="Normalization-Free CNN (Scaled Weight Std, No BatchNorm)",
        dataset="ImageWoof (10-class ImageNet subset)",
        resolution=(224, 224),
        batch_size=256,
        epoch_range=(50, 150),
        default_epochs=100,
        default_steps=3500,
        warmup_epochs=5,
        eval_interval_epochs=10,
        learning_rates={
            "LuminaV_Buffer2_Dual": (8e-4, 3e-4),
            "LuminaV_Buffer1_TDCLM": (8e-4, 3e-4),
            "LuminaV_T2_Triangle": (8e-4, 3e-4),
            "LuminaV_T1_Triangle": (8e-4, 3e-4),
            "AdamW_Native_BF16": (1e-3, 3e-4),
            "AdamW_FP32_Master": (1e-3, 3e-4),
            "Lion_Native_BF16": (1e-4, 3e-5),
            "Lion_FP32_Master": (1e-4, 3e-5),
        },
        primary_metrics=("Top-1 Val Acc (%)", "Top-5 Val Acc (%)", "Val Loss", "R_{t,l}"),
    ),
    "V-A3": VEvalTaskSpec(
        code="V-A3",
        track="V-A",
        backbone="ConvNeXt-V2-Tiny (~28.6M)",
        upstream_api='timm.create_model("convnextv2_tiny", pretrained=False, num_classes=100)',
        paradigm="Depthwise ConvNet (7x7 Conv + LN + GRN)",
        dataset="Mini-ImageNet (100-class ImageNet subset)",
        resolution=(128, 128),
        batch_size=256,
        epoch_range=(50, 200),
        default_epochs=100,
        default_steps=19500,
        warmup_epochs=10,
        eval_interval_epochs=10,
        learning_rates={
            "LuminaV_Buffer2_Dual": (8e-4, 3e-4),
            "LuminaV_Buffer1_TDCLM": (8e-4, 3e-4),
            "LuminaV_T2_Triangle": (8e-4, 3e-4),
            "LuminaV_T1_Triangle": (8e-4, 3e-4),
            "AdamW_Native_BF16": (8e-4, 3e-4),
            "AdamW_FP32_Master": (8e-4, 3e-4),
            "Lion_Native_BF16": (1e-4, 3e-5),
            "Lion_FP32_Master": (1e-4, 3e-5),
        },
        primary_metrics=("Top-1 Val Acc (%)", "Top-5 Val Acc (%)", "Val Loss", "R_{t,l}"),
    ),
    "V-A4": VEvalTaskSpec(
        code="V-A4",
        track="V-A",
        backbone="ViT-Small (Patch 8x8, ~22.0M)",
        upstream_api='timm.create_model("vit_small_patch16_224", pretrained=False, img_size=128, patch_size=8, num_classes=100)',
        paradigm="Vision Transformer (Multi-Head Self-Attention)",
        dataset="Mini-ImageNet (100-class ImageNet subset)",
        resolution=(128, 128),
        batch_size=256,
        epoch_range=(50, 200),
        default_epochs=100,
        default_steps=19500,
        warmup_epochs=10,
        eval_interval_epochs=10,
        learning_rates={
            "LuminaV_Buffer2_Dual": (8e-4, 3e-4),
            "LuminaV_Buffer1_TDCLM": (8e-4, 3e-4),
            "LuminaV_T2_Triangle": (8e-4, 3e-4),
            "LuminaV_T1_Triangle": (8e-4, 3e-4),
            "AdamW_Native_BF16": (8e-4, 3e-4),
            "AdamW_FP32_Master": (8e-4, 3e-4),
            "Lion_Native_BF16": (1e-4, 3e-5),
            "Lion_FP32_Master": (1e-4, 3e-5),
        },
        primary_metrics=("Top-1 Val Acc (%)", "Top-5 Val Acc (%)", "Val Loss", "R_{t,l}"),
    ),
    "V-A5": VEvalTaskSpec(
        code="V-A5",
        track="V-A",
        backbone="SiT-S/2 (Scalable Interpolant Transformer, ~33.0M)",
        upstream_api='SiT_models["SiT-S/2"](input_size=32, num_classes=10)',
        paradigm="Generative Vision (Rectified Flow Matching)",
        dataset="CIFAR-10",
        resolution=(32, 32),
        batch_size=256,
        epoch_range=(50, 200),
        default_epochs=100,
        default_steps=19500,
        warmup_epochs=5,
        eval_interval_epochs=10,
        learning_rates={
            "LuminaV_Buffer2_Dual": (5e-4, 3e-4),
            "LuminaV_Buffer1_TDCLM": (5e-4, 3e-4),
            "LuminaV_T2_Triangle": (5e-4, 3e-4),
            "LuminaV_T1_Triangle": (5e-4, 3e-4),
            "AdamW_Native_BF16": (5e-4, 3e-4),
            "AdamW_FP32_Master": (5e-4, 3e-4),
            "Lion_Native_BF16": (1e-4, 3e-5),
            "Lion_FP32_Master": (1e-4, 3e-5),
        },
        primary_metrics=("Held-Out Flow Velocity MSE Loss", "FID"),
    ),
}

TRACK_VB_TASKS: Dict[str, VEvalTaskSpec] = {
    "V-B1": VEvalTaskSpec(
        code="V-B1",
        track="V-B",
        backbone="RT-DETR-R18 / FCOS-ResNet50",
        upstream_api='AutoModelForObjectDetection.from_pretrained("PekingU/rtdetr_r18vd")',
        paradigm="End-to-End Object Detection Fine-Tuning",
        dataset="Pascal VOC 2007 (cppe-5 smoke only)",
        resolution=(480, 480),
        batch_size=16,
        epoch_range=(15, 35),
        default_epochs=25,
        default_steps=1600,
        warmup_epochs=2,
        eval_interval_epochs=5,
        learning_rates={
            "LuminaV_Buffer2_Dual": (1e-4, 2e-4),
            "LuminaV_Buffer1_TDCLM": (1e-4, 2e-4),
            "LuminaV_T2_Triangle": (1e-4, 2e-4),
            "LuminaV_T1_Triangle": (1e-4, 2e-4),
            "AdamW_Native_BF16": (1e-4, 2e-4),
            "AdamW_FP32_Master": (1e-4, 2e-4),
            "Lion_Native_BF16": (3e-5, 6e-5),
            "Lion_FP32_Master": (3e-5, 6e-5),
        },
        primary_metrics=("COCO mAP_{50:95}", "mAP_{50}", "Val Box/Focal Loss"),
    ),
    "V-B2": VEvalTaskSpec(
        code="V-B2",
        track="V-B",
        backbone="ViT-Base/16 & ConvNeXt-Base",
        upstream_api='timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=37)',
        paradigm="Fine-Grained High-Resolution Classification Fine-Tuning",
        dataset="Oxford-IIIT Pet (37 classes)",
        resolution=(224, 224),
        batch_size=64,
        epoch_range=(10, 30),
        default_epochs=20,
        default_steps=1160,
        warmup_epochs=2,
        eval_interval_epochs=2,
        learning_rates={
            "LuminaV_Buffer2_Dual": (1e-4, 5e-5),
            "LuminaV_Buffer1_TDCLM": (1e-4, 5e-5),
            "LuminaV_T2_Triangle": (1e-4, 5e-5),
            "LuminaV_T1_Triangle": (1e-4, 5e-5),
            "AdamW_Native_BF16": (1e-4, 5e-5),
            "AdamW_FP32_Master": (1e-4, 5e-5),
            "Lion_Native_BF16": (3e-5, 1.5e-5),
            "Lion_FP32_Master": (3e-5, 1.5e-5),
        },
        primary_metrics=("Top-1 Val Acc (%)", "Top-5 Val Acc (%)", "Val CE Loss"),
    ),
}


def compute_cosine_lr_with_warmup(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.05,
) -> float:
    """Standard LSE-Methodology V-Eval linear warmup + cosine annealing learning rate schedule."""
    if step <= 0:
        return 0.0
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (float(step) / float(warmup_steps))
    if total_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def compute_matrix_update_ratios(
    prev_weights: Dict[str, Tensor],
    model: nn.Module,
    in_warmup: bool = False,
) -> Tuple[float, float]:
    """
    Computes (min R_{t,l}, max R_{t,l}) across >= 2D non-zero weight tensors where
    R_{t,l} = ||theta_{t,l} - theta_{t-1,l}||_2 / max(||theta_{t-1,l}||_2, 1e-3),
    exempting zero-initialized layers (RMS < 1e-3) only during warmup and skipping
    sparse layers with zero gradient on the current step.
    """
    ratios: List[float] = []
    for name, p in model.named_parameters():
        if name not in prev_weights or p.ndim < 2 or p.squeeze().ndim < 2:
            continue
        if p.grad is not None and float(p.grad.detach().abs().max().item()) == 0.0:
            continue
        w_prev = prev_weights[name]
        denom = float(torch.linalg.vector_norm(w_prev.float()).item())
        rms = denom / math.sqrt(float(p.numel()))
        if in_warmup and rms < 1e-3:
            continue
        if denom > 1e-12 or not in_warmup:
            delta = float(torch.linalg.vector_norm((p.detach().float() - w_prev.float())).item())
            ratios.append(delta / max(denom, 1e-3))
    if not ratios:
        return 0.0, 0.0
    return min(ratios), max(ratios)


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


def evaluate_veval_pareto_verdict(
    candidate: VEvalRunMetrics,
    baseline_adamw_bf16: VEvalRunMetrics,
    reference_adamw_fp32: Optional[VEvalRunMetrics] = None,
    baseline_lion_bf16: Optional[VEvalRunMetrics] = None,
) -> VEvalParetoVerdict:
    """
    Evaluates Two-Class Acceptance for LSE-Methodology P8 (V-Eval) against AdamW_Native_BF16,
    AdamW_FP32_Master, and (for Class II <= 2.5 B/p candidates) Lion_Native_BF16:
    - Class I (Full-State / Dual-Buffer, > 2.5 B/p):
      REJ-1 ^ REJ-2 pass, delta VRAM_opt <= 0.0 GB, step latency <= 1.15x baseline, and
      non-inferior validation quality (delta Acc_Top1 >= -0.2 pp, delta mAP_50:95 >= -0.2 pp,
      delta L_FM <= +0.002, or delta L_val <= +0.01 nats when only loss is tracked).
    - Class II (Single-Buffer / Compressed-State, <= 2.5 B/p):
      REJ-1 ^ REJ-2 pass, VRAM_opt reduction >= 35.0% vs AdamW_Native_BF16 (and >= 70.0% vs
      AdamW_FP32_Master; within +25.0% of Lion_Native_BF16 when provided), step latency within
      +15% of AdamW_Native_BF16 (and faster than AdamW_FP32_Master), conjunctive (AND) quality
      bounds (delta L_val <= 0.25 nats and applicable Top-1/mAP/L_FM bounds), and conjunctive
      non-inferiority vs Lion_Native_BF16.
    """
    is_class_i = ("Buffer2" in candidate.contender) or ("T2" in candidate.contender)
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

    if is_class_i:
        tier = "Class I (Dual-Buffer / Full-State)"
        vram_ok = (candidate.vram_opt_gb - baseline_adamw_bf16.vram_opt_gb) <= 1e-4
        latency_ok = candidate.opt_step_ms <= (1.15 * baseline_adamw_bf16.opt_step_ms)
        qual_checks: List[bool] = []
        if delta_acc is not None:
            qual_checks.append(delta_acc >= -0.2)
        if delta_map is not None:
            qual_checks.append(delta_map >= -0.2)
        if delta_fm is not None:
            qual_checks.append(delta_fm <= 0.002)
        if not qual_checks:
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
        qual_checks = [delta_loss <= 0.25]
        if delta_acc is not None:
            qual_checks.append(delta_acc >= -1.5)
        if delta_map is not None:
            qual_checks.append(delta_map >= -1.0)
        if delta_fm is not None:
            qual_checks.append(delta_fm <= 0.02)
        lion_qual_ok = True
        if baseline_lion_bf16 is not None:
            lion_checks: List[bool] = []
            if delta_loss_lion is not None:
                lion_checks.append(delta_loss_lion <= 0.05)
            if delta_acc_lion is not None:
                lion_checks.append(delta_acc_lion >= -0.5)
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
    )
