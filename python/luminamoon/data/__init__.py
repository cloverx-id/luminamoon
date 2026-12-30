from __future__ import annotations

from ._ffi import (
    dataloader_cpu_isa as data_cpu_isa,
    suggest_closest_matches,
)
from . import collate, image, loader, packing, pipeline, ring_buffer
from .checkpoint import StateTracker, StreamCoordinate
from .cleaner import TextCleaner, clean_batch, clean_text
from .collate import create_resumable_collate
from .dedup import StreamDeduplicator, hash_record
from .fused import FusedPipeline, fused_process_batch
from .global_dedup import BucketMergeStats, PartitionedHashDeduplicator
from .image import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImagePrefetcher,
    ImageShardReader,
    LuneImage,
    dhash_hamming,
    dhash_image_blobs,
    filter_image_headers,
    fused_image_preprocess,
    fused_mixup_cutmix,
    inspect_image_headers,
    pack_image_shard,
    patchify_images,
    unpatchify_images,
)
from .lune import LUNE_EXTENSION, LUNE_MAGIC, LuneReader, LuneWriter, is_lune_file
from .loader import DataPipeline
from .masker import PIIMasker, mask_pii
from .minhash import MinHashDeduplicator, jaccard_similarity
from .packing import SequencePacker, TokenBatch, verify_causal_label_alignment
from .packed_bytes import PackedByteTensor
from .pin_hash import HashPinFilter
from .pipeline import ResumablePipeline
from .prefetcher import PrefetchStats, PreTensorPrefetcher
from .quality import QualityFilter, filter_quality, is_high_quality
from .ring_buffer import TokenRingBuffer
from .serialization import (
    serialize_to_arrow,
    serialize_to_jsonl,
    serialize_to_parquet,
)
from .lune_string import LuneString, StringTensor
from .sharded import (
    DistributedShardPlanner,
    FeistelPermuter,
    RemoteRangeReader,
    ShardDescriptor,
)
from .tokenizer import FastBPETokenizer
from .unigram import UnigramTokenizer

__all__ = [
    "BucketMergeStats",
    "DataPipeline",
    "DistributedShardPlanner",
    "FastBPETokenizer",
    "FeistelPermuter",
    "FusedPipeline",
    "HashPinFilter",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ImagePrefetcher",
    "ImageShardReader",
    "LuneImage",
    "LUNE_EXTENSION",
    "LUNE_MAGIC",
    "LuneReader",
    "LuneString",
    "LuneWriter",
    "MinHashDeduplicator",
    "PIIMasker",
    "PackedByteTensor",
    "PartitionedHashDeduplicator",
    "PreTensorPrefetcher",
    "PrefetchStats",
    "QualityFilter",
    "RemoteRangeReader",
    "ResumablePipeline",
    "SequencePacker",
    "ShardDescriptor",
    "StateTracker",
    "StreamCoordinate",
    "StreamDeduplicator",
    "StringTensor",
    "TextCleaner",
    "TokenBatch",
    "TokenRingBuffer",
    "UnigramTokenizer",
    "clean_batch",
    "clean_text",
    "collate",
    "create_resumable_collate",
    "data_cpu_isa",
    "dhash_hamming",
    "dhash_image_blobs",
    "filter_image_headers",
    "filter_quality",
    "fused_image_preprocess",
    "fused_mixup_cutmix",
    "fused_process_batch",
    "hash_record",
    "image",
    "inspect_image_headers",
    "is_high_quality",
    "is_lune_file",
    "jaccard_similarity",
    "loader",
    "mask_pii",
    "pack_image_shard",
    "packing",
    "patchify_images",
    "pipeline",
    "ring_buffer",
    "serialize_to_arrow",
    "serialize_to_jsonl",
    "serialize_to_parquet",
    "suggest_closest_matches",
    "unpatchify_images",
    "verify_causal_label_alignment",
]


def __dir__() -> list[str]:
    return sorted(__all__)
