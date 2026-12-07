from __future__ import annotations

from .cautious import (
    VALID_CAUTIOUS_MODES,
    CautiousMode,
    LuminaVCautiousExperimental,
    is_triton_momentum_only_available,
)
from .kernels import (
    is_triton_fp8_packed16_available,
    launch_triton_fp4_packed8_step,
    launch_triton_fp8_packed16_step,
    launch_triton_mix_fp8_fp4_step,
)
from .spectral import (
    L1SphereConstraint,
    LuminaVHybridSpectralExperimental,
    project_l1_sphere,
    tiled_newton_schulz,
)
from .swd import ScaledWeightDecayScheduler, apply_scaled_weight_decay
from .t2_l1 import (
    LuminaVL1Experimental,
    StateMode,
    VarianceMode,
    native_fp8_supported,
    pack_2x8_into_int16,
    unpack_int16_to_2x8,
)

__all__ = [
    "CautiousMode",
    "L1SphereConstraint",
    "LuminaVCautiousExperimental",
    "LuminaVHybridSpectralExperimental",
    "LuminaVL1Experimental",
    "ScaledWeightDecayScheduler",
    "StateMode",
    "VALID_CAUTIOUS_MODES",
    "VarianceMode",
    "apply_scaled_weight_decay",
    "is_triton_fp8_packed16_available",
    "is_triton_momentum_only_available",
    "launch_triton_fp4_packed8_step",
    "launch_triton_fp8_packed16_step",
    "launch_triton_mix_fp8_fp4_step",
    "native_fp8_supported",
    "pack_2x8_into_int16",
    "project_l1_sphere",
    "tiled_newton_schulz",
    "unpack_int16_to_2x8",
]


def __dir__() -> list[str]:
    return sorted(__all__)
