from __future__ import annotations

import importlib
import os
import sys
from typing import TYPE_CHECKING, Any
import warnings

from ._version import __version__, get_version

_SUPPRESS_WARNING_VALUES = frozenset({"1", "true", "yes", "on"})


def _warn_python310_deprecation(
    version_info: tuple[int, ...] | None = None,
    *,
    stacklevel: int = 2,
) -> None:
    ver = sys.version_info if version_info is None else version_info
    if (
        ver < (3, 11)
        and os.environ.get("LUMINAMOON_SUPPRESS_WARNINGS", "").strip().lower() not in _SUPPRESS_WARNING_VALUES
    ):
        warnings.warn(
            "Python 3.10 support in luminamoon is deprecated and will end in 2.2.0 "
            "(Python 3.10 remains supported through 2.0.x and 2.1.x). "
            "Upgrade to Python 3.11 or newer, or set LUMINAMOON_SUPPRESS_WARNINGS=1 to silence this warning.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )


_warn_python310_deprecation(stacklevel=3)

if TYPE_CHECKING:
    from . import cli, data, experimental, nn, optimizer
    from .data import (
        DataPipeline,
        FusedPipeline,
        HashPinFilter,
        LuneImage,
        LuneReader,
        LuneString,
        LuneWriter,
        MinHashDeduplicator,
        PIIMasker,
        QualityFilter,
        ResumablePipeline,
        SequencePacker,
        StateTracker,
        StreamCoordinate,
        StreamDeduplicator,
        StringTensor,
        TextCleaner,
        TokenBatch,
        TokenRingBuffer,
        clean_batch,
        clean_text,
        create_resumable_collate,
        data_cpu_isa,
        filter_quality,
        fused_process_batch,
        hash_record,
        is_high_quality,
        is_lune_file,
        jaccard_similarity,
        mask_pii,
        serialize_to_arrow,
        serialize_to_jsonl,
        serialize_to_parquet,
        suggest_closest_matches,
        verify_causal_label_alignment,
    )
    from .nn import (
        DynamicRaTanh,
        L1BatchNorm2d,
        LinearCrossEntropy,
        RaAttention,
        RaBatchNorm2d,
        RaGELU,
        RaGLU,
        RaMoE,
        RaNorm,
        RaSwiGLU,
        RaTanh,
        linear_cross_entropy,
        permute_tokens_by_expert,
        pos_ra_gate,
        ra_attention,
        ra_gelu,
        ra_glu,
        ra_softmax,
        ra_swiglu,
        ra_tanh,
    )
    from .optimizer import AutoTune, LuminaV
    from .cli import format_help, help

_SUBMODULES = frozenset({"cli", "data", "experimental", "nn", "optimizer"})

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AutoTune": (".optimizer", "AutoTune"),
    "LuminaV": (".optimizer", "LuminaV"),
    "help": (".cli", "help"),
    "format_help": (".cli", "format_help"),
    # Neural network components
    "L1BatchNorm2d": (".nn", "L1BatchNorm2d"),
    "RaNorm": (".nn", "RaNorm"),
    "RaBatchNorm2d": (".nn", "RaBatchNorm2d"),
    "DynamicRaTanh": (".nn", "DynamicRaTanh"),
    "RaTanh": (".nn", "RaTanh"),
    "ra_tanh": (".nn", "ra_tanh"),
    "RaGELU": (".nn", "RaGELU"),
    "ra_gelu": (".nn", "ra_gelu"),
    "pos_ra_gate": (".nn", "pos_ra_gate"),
    "ra_swiglu": (".nn", "ra_swiglu"),
    "RaSwiGLU": (".nn", "RaSwiGLU"),
    "ra_glu": (".nn", "ra_glu"),
    "RaGLU": (".nn", "RaGLU"),
    "RaAttention": (".nn", "RaAttention"),
    "ra_attention": (".nn", "ra_attention"),
    "ra_softmax": (".nn", "ra_softmax"),
    "LinearCrossEntropy": (".nn", "LinearCrossEntropy"),
    "linear_cross_entropy": (".nn", "linear_cross_entropy"),
    "RaMoE": (".nn", "RaMoE"),
    "permute_tokens_by_expert": (".nn", "permute_tokens_by_expert"),
    # Data pipeline components
    "DataPipeline": (".data", "DataPipeline"),
    "FusedPipeline": (".data", "FusedPipeline"),
    "HashPinFilter": (".data", "HashPinFilter"),
    "LuneImage": (".data", "LuneImage"),
    "LuneReader": (".data", "LuneReader"),
    "LuneString": (".data", "LuneString"),
    "LuneWriter": (".data", "LuneWriter"),
    "MinHashDeduplicator": (".data", "MinHashDeduplicator"),
    "PIIMasker": (".data", "PIIMasker"),
    "QualityFilter": (".data", "QualityFilter"),
    "ResumablePipeline": (".data", "ResumablePipeline"),
    "SequencePacker": (".data", "SequencePacker"),
    "StateTracker": (".data", "StateTracker"),
    "StreamCoordinate": (".data", "StreamCoordinate"),
    "StreamDeduplicator": (".data", "StreamDeduplicator"),
    "StringTensor": (".data", "StringTensor"),
    "TextCleaner": (".data", "TextCleaner"),
    "TokenBatch": (".data", "TokenBatch"),
    "TokenRingBuffer": (".data", "TokenRingBuffer"),
    "clean_batch": (".data", "clean_batch"),
    "clean_text": (".data", "clean_text"),
    "create_resumable_collate": (".data", "create_resumable_collate"),
    "data_cpu_isa": (".data", "data_cpu_isa"),
    "filter_quality": (".data", "filter_quality"),
    "fused_process_batch": (".data", "fused_process_batch"),
    "hash_record": (".data", "hash_record"),
    "is_high_quality": (".data", "is_high_quality"),
    "is_lune_file": (".data", "is_lune_file"),
    "jaccard_similarity": (".data", "jaccard_similarity"),
    "mask_pii": (".data", "mask_pii"),
    "serialize_to_arrow": (".data", "serialize_to_arrow"),
    "serialize_to_jsonl": (".data", "serialize_to_jsonl"),
    "serialize_to_parquet": (".data", "serialize_to_parquet"),
    "suggest_closest_matches": (".data", "suggest_closest_matches"),
    "verify_causal_label_alignment": (".data", "verify_causal_label_alignment"),
}

__all__ = [
    "__version__",
    "get_version",
    "help",
    "format_help",
    "cli",
    "data",
    "experimental",
    "nn",
    "optimizer",
    "AutoTune",
    "LuminaV",
    "L1BatchNorm2d",
    "RaNorm",
    "RaBatchNorm2d",
    "DynamicRaTanh",
    "RaTanh",
    "ra_tanh",
    "RaGELU",
    "ra_gelu",
    "pos_ra_gate",
    "ra_swiglu",
    "RaSwiGLU",
    "ra_glu",
    "RaGLU",
    "RaAttention",
    "ra_attention",
    "ra_softmax",
    "LinearCrossEntropy",
    "linear_cross_entropy",
    "RaMoE",
    "permute_tokens_by_expert",
    "DataPipeline",
    "FusedPipeline",
    "HashPinFilter",
    "LuneImage",
    "LuneReader",
    "LuneString",
    "LuneWriter",
    "MinHashDeduplicator",
    "PIIMasker",
    "QualityFilter",
    "ResumablePipeline",
    "SequencePacker",
    "StateTracker",
    "StreamCoordinate",
    "StreamDeduplicator",
    "StringTensor",
    "TextCleaner",
    "TokenBatch",
    "TokenRingBuffer",
    "clean_batch",
    "clean_text",
    "create_resumable_collate",
    "data_cpu_isa",
    "filter_quality",
    "fused_process_batch",
    "hash_record",
    "is_high_quality",
    "is_lune_file",
    "jaccard_similarity",
    "mask_pii",
    "serialize_to_arrow",
    "serialize_to_jsonl",
    "serialize_to_parquet",
    "suggest_closest_matches",
    "verify_causal_label_alignment",
]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_path, attr_name = target
        mod = importlib.import_module(mod_path, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    from ._migration_hints import REMOVED_NN_MIGRATION, REMOVED_TOP_LEVEL_EXPORTS

    msg = REMOVED_TOP_LEVEL_EXPORTS.get(name)
    if msg is not None:
        raise AttributeError(msg)
    nn_hint = REMOVED_NN_MIGRATION.get(name)
    if nn_hint is not None:
        raise AttributeError(f"luminamoon.{name}: {nn_hint}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
