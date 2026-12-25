from __future__ import annotations

from .dynamic_chunking import (
    DynamicChunkState,
    DynamicChunker,
    DynamicChunkingRouter,
    hnet_ema_scan,
    hnet_ratio_loss,
    string_tensor_to_byte_batch,
)
from .dynamic_erf import DynamicRaErf, ra_erf
from .fp4_2d import FP4TranspositionInvariantLinear, quantize_fp4_2d_block
from .hadamard import HadamardKVCacheQuantizer, HadamardRaNorm, hadamard_transform
from .kernels import is_triton_h16_available, triton_h16_transform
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
from .quaternion import QuaternionLinear, quaternion_linear
from .tmac import TMac2BitLinear, pack_2bit_weights, tmac_2bit_gemv_lut, unpack_2bit_weights

__all__ = [
    "DynamicChunkState",
    "DynamicChunker",
    "DynamicChunkingRouter",
    "DynamicRaErf",
    "FP4TranspositionInvariantLinear",
    "HadamardKVCacheQuantizer",
    "HadamardRaNorm",
    "PrecisionMode",
    "PrecisionWrapper",
    "QuaternionLinear",
    "ResolvedPrecisionMode",
    "ScaleResilientConv2d",
    "ScaleResilientLinear",
    "TMac2BitLinear",
    "hadamard_transform",
    "hnet_ema_scan",
    "hnet_ratio_loss",
    "is_triton_h16_available",
    "pack_2bit_weights",
    "quantize_e8m0_tensor",
    "quantize_fp4_2d_block",
    "quaternion_linear",
    "ra_erf",
    "string_tensor_to_byte_batch",
    "tmac_2bit_gemv_lut",
    "triton_h16_transform",
    "unpack_2bit_weights",
    "unwrap_scale_resilient",
    "wrap_scale_resilient",
]


def __dir__() -> list[str]:
    return sorted(__all__)
