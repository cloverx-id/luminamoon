"""Lumina Moon Neural Network Components."""

from __future__ import annotations

from . import activation, attention, blocks, dynamic_tanh, loss, memory, moe, norm, position, softmax
from ._compat import (
    BaseModule,
    is_cubecl_available,
    is_numpy_available,
    is_rust_simd_available,
    is_torch_available,
    is_triton_available,
)
from .activation import (
    RaGELU,
    RaGLU,
    RaSwiGLU,
    RaTanh,
    pos_ra_gate,
    ra_gelu,
    ra_glu,
    ra_swiglu,
    ra_tanh,
)
from .attention import (
    LatentKVAttention,
    RaAttention,
    SlotCrossAttention,
    get_attention_backend,
    ra_attention,
    use_attention_backend,
)
from .blocks import (
    ResidualRollout,
    ReversibleDKDBlock,
    ReversibleDKDStack,
    resolve_selective_reversible,
)
from .dynamic_tanh import DynamicRaTanh
from .loss import LinearCrossEntropy, linear_cross_entropy
from .memory import CausalMemoryTap, DirectiveGate, OrthogonalHub, TwoTierMemory, assert_causal_no_leak
from .moe import RaMoE, permute_tokens_by_expert
from .norm import L1BatchNorm2d, RaBatchNorm2d, RaNorm
from .position import DistanceDecayBias, QRoPE, Sinusoidal3DEmbedding, qrope
from .position_2d import QRoPE2D
from .softmax import ra_softmax

__all__ = [
    # Submodules
    "activation",
    "attention",
    "blocks",
    "dynamic_tanh",
    "loss",
    "memory",
    "moe",
    "norm",
    "position",
    "softmax",
    # Environment
    "BaseModule",
    "is_torch_available",
    "is_numpy_available",
    "is_triton_available",
    "is_rust_simd_available",
    "is_cubecl_available",
    # Normalization
    "L1BatchNorm2d",
    "RaNorm",
    "RaBatchNorm2d",
    "DynamicRaTanh",
    # Activation & Gated Units
    "ra_tanh",
    "RaTanh",
    "ra_gelu",
    "RaGELU",
    "pos_ra_gate",
    "ra_swiglu",
    "RaSwiGLU",
    "ra_glu",
    "RaGLU",
    # Positional Encoding & Distance Bias
    "qrope",
    "QRoPE",
    "QRoPE2D",
    "DistanceDecayBias",
    "Sinusoidal3DEmbedding",
    # Softmax & Attention
    "ra_softmax",
    "ra_attention",
    "RaAttention",
    "LatentKVAttention",
    "SlotCrossAttention",
    "use_attention_backend",
    "get_attention_backend",
    # Blocks
    "ReversibleDKDBlock",
    "ReversibleDKDStack",
    "resolve_selective_reversible",
    "ResidualRollout",
    # Memory & Hub
    "OrthogonalHub",
    "DirectiveGate",
    "TwoTierMemory",
    "CausalMemoryTap",
    "assert_causal_no_leak",
    # Loss
    "linear_cross_entropy",
    "LinearCrossEntropy",
    # Mixture-of-Experts
    "RaMoE",
    "permute_tokens_by_expert",
]

from .._migration_hints import REMOVED_NN_MIGRATION as _REMOVED_NN_MIGRATION


def __getattr__(name: str):
    hint = _REMOVED_NN_MIGRATION.get(name)
    if hint is not None:
        raise AttributeError(f"luminamoon.nn.{name}: {hint}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
