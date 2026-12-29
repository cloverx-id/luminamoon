from __future__ import annotations

from ._ffi import (
    dataloader_cpu_isa as data_cpu_isa,
    suggest_closest_matches,
)
from . import collate, loader, packing, pipeline, ring_buffer
from .checkpoint import StateTracker, StreamCoordinate
from .cleaner import TextCleaner, clean_batch, clean_text
from .collate import create_resumable_collate
from .dedup import StreamDeduplicator, hash_record
from .fused import FusedPipeline, fused_process_batch
from .lmst import LMST_EXTENSION, LMST_MAGIC, LMSTReader, LMSTWriter, is_lmst_file
from .loader import DataPipeline
from .masker import PIIMasker, mask_pii
from .minhash import MinHashDeduplicator, jaccard_similarity
from .packing import SequencePacker, TokenBatch, verify_causal_label_alignment
from .pin_hash import HashPinFilter
from .pipeline import ResumablePipeline
from .quality import QualityFilter, filter_quality, is_high_quality
from .ring_buffer import TokenRingBuffer
from .serialization import (
    serialize_to_arrow,
    serialize_to_jsonl,
    serialize_to_parquet,
)
from .lune_string import LuneString, StringTensor

__all__ = [
    "DataPipeline",
    "FusedPipeline",
    "HashPinFilter",
    "LMST_EXTENSION",
    "LMST_MAGIC",
    "LMSTReader",
    "LMSTWriter",
    "LuneString",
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
    "collate",
    "create_resumable_collate",
    "data_cpu_isa",
    "filter_quality",
    "fused_process_batch",
    "hash_record",
    "is_high_quality",
    "is_lmst_file",
    "jaccard_similarity",
    "loader",
    "mask_pii",
    "packing",
    "pipeline",
    "ring_buffer",
    "serialize_to_arrow",
    "serialize_to_jsonl",
    "serialize_to_parquet",
    "suggest_closest_matches",
    "verify_causal_label_alignment",
]


def __dir__() -> list[str]:
    return sorted(__all__)
