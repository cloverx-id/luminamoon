"""Compatibility re-exports for fused FP16 kernels promoted to ``luminamoon.optimizer``."""

from __future__ import annotations

from luminamoon.optimizer._fp16_fused_kernels import (
    is_triton_fp16_fused_scale_available,
    launch_triton_fp16_fused_scale_step,
    step_eager_fp16_fused_scale,
)

__all__ = [
    "is_triton_fp16_fused_scale_available",
    "launch_triton_fp16_fused_scale_step",
    "step_eager_fp16_fused_scale",
]
