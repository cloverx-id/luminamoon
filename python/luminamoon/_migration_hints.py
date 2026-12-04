from __future__ import annotations

from typing import Dict

REMOVED_TOP_LEVEL_EXPORTS: Dict[str, str] = {
    "list_versions": (
        "'luminamoon.list_versions' was removed in v2.0.0. Multi-version switching was removed; "
        "use 'luminamoon.get_version()' for the package version or 'LuminaV.get_math_version()' for optimizer math."
    ),
    "set_version": (
        "'luminamoon.set_version' was removed in v2.0.0. Multi-version switching was removed; "
        "LuminaV always uses math v2.0.0 ('LuminaV.MATH_VERSION')."
    ),
}

REMOVED_NN_MIGRATION: Dict[str, str] = {
    "PosRaGLU": "Removed in v2.0.0. Use `RaSwiGLU` (general FFN) or `RaGLU` (hard-bounded FFN) instead.",
    "pos_ra_glu": "Removed in v2.0.0. Use `ra_swiglu` or `ra_glu` instead.",
    "TriGLU": "Removed in v2.0.0. Use `RaSwiGLU` instead.",
    "RaEMA": "Removed in v2.0.0. Use `RaAttention(qk_norm=True, is_causal=True)` instead.",
    "ra_ema": "Removed in v2.0.0. Use `ra_attention(..., is_causal=True)` instead.",
    "RationalMoE": "Renamed in v2.0.0. Use `RaMoE` instead.",
    "HybridRationalMoE": "Renamed in v2.0.0. Use `RaMoE(..., num_shared_experts=...)` instead.",
    "FusedLinearCrossEntropy": "Renamed in v2.0.0. Use `LinearCrossEntropy` instead.",
    "flash_ra_attention": "Renamed in v2.0.0. Use `ra_attention` instead.",
    "L1Norm": "Renamed in v2.0.0. Use `RaNorm` instead.",
    "L1LayerNorm": "Renamed in v2.0.0. Use `RaNorm` instead.",
    "L1BatchNorm2d": "Renamed in v2.0.0. Use `RaBatchNorm2d` instead.",
    "RationalTanh": "Renamed in v2.0.0. Use `RaTanh` instead.",
    "RationalGELU": "Renamed in v2.0.0. Use `RaGELU` instead.",
}
