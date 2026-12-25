from __future__ import annotations

from .dynamic_erf import DynamicRaErf, ra_erf
from .fp4_2d import FP4TranspositionInvariantLinear, quantize_fp4_2d_block
from .hadamard import HadamardKVCacheQuantizer, HadamardRaNorm, hadamard_transform
from .kernels import is_triton_h16_available, triton_h16_transform
from .mxfp4_recipe import MXFP4Linear, quantize_mxfp4, random_hadamard_transform
from .precision_wrapper import (
    PrecisionMode,
    PrecisionWrapper,
    ResolvedPrecisionMode,
    ScaleResilientConv2d,
    ScaleResilientLinear,
    quantize_e8m0_tensor,
    unwrap_scale_resilient,
    wrap_scale_resilient,
)
from .qk_clip import QKClipController, QKClipStepStats, compute_max_attention_logits, qk_clip_weights
from .quaternion import QuaternionLinear, quaternion_linear
from .tmac import TMac2BitLinear, pack_2bit_weights, tmac_2bit_gemv_lut, unpack_2bit_weights

__all__ = [
    "DynamicRaErf",
    "FP4TranspositionInvariantLinear",
    "HadamardKVCacheQuantizer",
    "HadamardRaNorm",
    "MXFP4Linear",
    "PrecisionMode",
    "PrecisionWrapper",
    "QKClipController",
    "QKClipStepStats",
    "QuaternionLinear",
    "ResolvedPrecisionMode",
    "ScaleResilientConv2d",
    "ScaleResilientLinear",
    "TMac2BitLinear",
    "compute_max_attention_logits",
    "hadamard_transform",
    "is_triton_h16_available",
    "pack_2bit_weights",
    "qk_clip_weights",
    "quantize_e8m0_tensor",
    "quantize_fp4_2d_block",
    "quantize_mxfp4",
    "quaternion_linear",
    "ra_erf",
    "random_hadamard_transform",
    "tmac_2bit_gemv_lut",
    "triton_h16_transform",
    "unpack_2bit_weights",
    "unwrap_scale_resilient",
    "wrap_scale_resilient",
]


def __dir__() -> list[str]:
    return sorted(__all__)
