from __future__ import annotations

from collections.abc import Sequence
from typing import Any, overload


class StreamCoordinate:
    shard_id: int
    byte_offset: int
    row_group_idx: int
    page_idx: int
    row_offset_in_page: int
    global_row_idx: int

    def __init__(
        self,
        shard_id: int = 0,
        byte_offset: int = 0,
        row_group_idx: int = 0,
        page_idx: int = 0,
        row_offset_in_page: int = 0,
        global_row_idx: int = 0,
    ) -> None: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(raw: bytes) -> StreamCoordinate: ...


class StreamDeduplicator:
    def __init__(
        self,
        initial_hashes: Sequence[int] | None = None,
        max_capacity: int | None = None,
    ) -> None: ...
    @staticmethod
    def compute_hash(payload: bytes) -> int: ...
    @staticmethod
    def compute_hash_128(payload: bytes) -> int: ...
    def is_seen(self, payload: bytes) -> bool: ...
    def try_add(self, payload: bytes, batch_id: int = 1) -> bool: ...
    def filter_batch(self, records: Sequence[str], batch_id: int = 1) -> list[str]: ...
    def commit(self, batch_id: int = 1) -> int: ...
    def commit_up_to(self, batch_id: int = 1) -> int: ...
    def rollback(self, batch_id: int = 1) -> int: ...
    def clear(self) -> None: ...
    def clear_all(self) -> None: ...
    def count(self) -> int: ...
    def save_wal(self, path: str) -> int: ...
    def load_wal(self, path: str) -> int: ...
    def export_hashes(self) -> list[int]: ...


class StateTracker:
    def __init__(self, meta_path: str) -> None: ...
    def read(self) -> StreamCoordinate: ...
    def update(
        self,
        shard_id: int = 0,
        byte_offset: int = 0,
        row_group_idx: int = 0,
        page_idx: int = 0,
        row_offset_in_page: int = 0,
        global_row_idx: int = 0,
        batch_id: int = 1,
    ) -> None: ...
    def commit(self, batch_id: int = 1) -> StreamCoordinate: ...
    def commit_up_to(self, batch_id: int = 1) -> StreamCoordinate: ...
    def rollback(self, batch_id: int = 1) -> StreamCoordinate: ...
    def rollback_all(self) -> StreamCoordinate: ...
    def committed_batch_id(self) -> int: ...
    def consumed_tokens(self) -> int: ...
    def set_consumed_tokens(self, tokens: int) -> None: ...


class QualityFilter:
    def __init__(
        self,
        min_chars: int = 0,
        max_chars: int = 0,
        min_words: int = 0,
        min_entropy: float = 0.0,
        max_repetition_ratio: float = 1.0,
        max_symbol_ratio: float = 1.0,
        min_punct_line_ratio: float = 0.0,
        max_dup_line_char_ratio: float = 1.0,
        max_short_line_ratio: float = 1.0,
    ) -> None: ...
    def is_high_quality(self, text: str) -> bool: ...
    def metrics(self, text: str) -> tuple[int, int, float, float, float, bool]: ...
    def line_metrics(self, text: str) -> tuple[float, float, float]: ...
    @overload
    def filter_batch(self, texts: LuneString) -> LuneString: ...
    @overload
    def filter_batch(self, texts: Sequence[str]) -> list[str]: ...
    def filter_batch(self, texts: Sequence[str] | LuneString) -> list[str] | LuneString: ...
    def filter_flags(self, texts: Sequence[str] | LuneString) -> list[bool]: ...


class MinHashDeduplicator:
    def __init__(
        self,
        threshold: float = 0.85,
        k_shingle: int = 5,
        num_perm: int = 64,
    ) -> None: ...
    def is_unique(self, text: str) -> bool: ...
    @overload
    def filter_batch(self, texts: LuneString) -> LuneString: ...
    @overload
    def filter_batch(self, texts: Sequence[str]) -> list[str]: ...
    def filter_batch(self, texts: Sequence[str] | LuneString) -> list[str] | LuneString: ...
    def similarity(self, text_a: str, text_b: str) -> float: ...
    def num_bands(self) -> int: ...
    def rows_per_band(self) -> int: ...
    def count(self) -> int: ...
    def clear(self) -> None: ...


def is_lune_file(path: str) -> bool: ...


class LuneWriter:
    def __init__(
        self,
        path: str,
        modality: str = "text",
        codec: str = "lz4",
        metadata_json: str | None = None,
    ) -> None: ...
    def write_text_block(self, tensor: LuneString) -> None: ...
    def write_text_blocks_parallel(self, tensors: Sequence[LuneString]) -> None: ...
    def write_text_list(self, texts: Sequence[str]) -> None: ...
    def write_image_block(self, images: Sequence[bytes]) -> None: ...
    def write_token_block(self, flat_ids: Sequence[int], offsets: Sequence[int]) -> None: ...
    def write_token_block_u16(self, flat_ids: Sequence[int], offsets: Sequence[int]) -> None: ...
    def write_token_block_u16_bytes(self, ids_le: Any, offsets_le: Any) -> None: ...
    def write_token_block_u32_bytes(self, ids_le: Any, offsets_le: Any) -> None: ...
    def write_multimodal_block(
        self,
        texts: LuneString,
        images: Sequence[bytes],
        token_ids: Sequence[int],
        token_offsets: Sequence[int],
    ) -> None: ...
    def write_multimodal_block_u16(
        self,
        texts: LuneString,
        images: Sequence[bytes],
        token_ids: Sequence[int],
        token_offsets: Sequence[int],
    ) -> None: ...
    def write_raw_rgb_block(
        self,
        widths: Sequence[int],
        heights: Sequence[int],
        labels: Sequence[int],
        rgb_blobs: Sequence[bytes],
    ) -> None: ...
    def finish(self) -> int: ...


class LuneReader:
    @staticmethod
    def open(path: str) -> LuneReader: ...
    @property
    def num_blocks(self) -> int: ...
    @property
    def total_rows(self) -> int: ...
    @property
    def modality(self) -> str: ...
    @property
    def codec(self) -> str: ...
    @property
    def metadata(self) -> str | None: ...
    def read_text_block(self, block_idx: int) -> LuneString: ...
    def read_text_blocks_parallel(self, block_indices: Sequence[int]) -> list[LuneString]: ...
    def read_text_slice(self, row_start: int, count: int) -> LuneString: ...
    def read_image_block(self, block_idx: int) -> list[bytes]: ...
    def read_token_block(self, block_idx: int) -> tuple[list[int], list[int]]: ...
    def read_token_block_u16(self, block_idx: int) -> tuple[list[int], list[int]]: ...
    def read_token_block_buffers(self, block_idx: int) -> tuple[bytes, bytes, str]: ...
    def read_raw_rgb_block(
        self, block_idx: int
    ) -> tuple[list[int], list[int], list[int], list[int], bytes]: ...
    def read_multimodal_block(
        self, block_idx: int
    ) -> tuple[LuneString, list[bytes], list[int], list[int]]: ...


class LuneString:
    @staticmethod
    def from_list(strings: Sequence[str]) -> LuneString: ...
    @staticmethod
    def from_gpu_buffers(offsets: Sequence[int], payload: bytes) -> LuneString: ...
    @staticmethod
    def from_arrow(obj: Any) -> LuneString: ...
    def __arrow_c_schema__(self) -> Any: ...
    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]: ...
    def to_gpu_buffers(self) -> tuple[bytes, bytes]: ...
    def to_offsets(self) -> list[int]: ...
    def to_payload(self) -> bytes: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> str: ...
    def get(self, index: int) -> str | None: ...
    def to_list(self) -> list[str]: ...
    def lengths(self) -> list[int]: ...
    def is_inlined_mask(self) -> list[bool]: ...
    def total_bytes(self) -> int: ...
    def filter_by_length(self, min_len: int, max_len: int | None = None) -> LuneString: ...
    def filter_by_prefix(self, prefix: str) -> LuneString: ...
    def hash_all(self) -> list[int]: ...


StringTensor = LuneString


def dataloader_cpu_isa() -> str: ...
def suggest_closest_matches(
    target: str,
    candidates: Sequence[str],
    max_suggestions: int = 3,
) -> list[str]: ...
def serialize_table_to_bytes(
    columns: Any,
    format: str = "parquet",
    hf_image_struct: bool = True,
) -> bytes: ...
def clean_single_record(
    raw: str,
    trim_whitespace: bool = True,
    normalize_newlines: bool = True,
    min_byte_len: int = 0,
    max_byte_len: int = 0,
    truncate_over_max: bool = False,
    json_extract_key: str | None = None,
) -> str | None: ...
def clean_batch_records(
    records: Sequence[str],
    trim_whitespace: bool = True,
    normalize_newlines: bool = True,
    min_byte_len: int = 0,
    max_byte_len: int = 0,
    truncate_over_max: bool = False,
    json_extract_key: str | None = None,
) -> list[str]: ...
def fused_pipeline_process_batch(
    records: Sequence[str] | LuneString,
    trim_whitespace: bool = True,
    normalize_newlines: bool = True,
    min_byte_len: int = 0,
    max_byte_len: int = 0,
    truncate_over_max: bool = False,
    json_extract_key: str | None = None,
    filter_quality: bool = False,
    min_chars: int = 0,
    max_chars: int = 0,
    min_words: int = 0,
    min_entropy: float = 0.0,
    max_repetition_ratio: float = 1.0,
    max_symbol_ratio: float = 1.0,
    deduplicator: Any = None,
    commit_dedup: bool = False,
    batch_id: int = 1,
) -> LuneString: ...
def fused_pipeline_process_batch_indexed(
    records: Sequence[str] | LuneString,
    trim_whitespace: bool = True,
    normalize_newlines: bool = True,
    min_byte_len: int = 0,
    max_byte_len: int = 0,
    truncate_over_max: bool = False,
    json_extract_key: str | None = None,
    filter_quality: bool = False,
    min_chars: int = 0,
    max_chars: int = 0,
    min_words: int = 0,
    min_entropy: float = 0.0,
    max_repetition_ratio: float = 1.0,
    max_symbol_ratio: float = 1.0,
    deduplicator: Any = None,
    commit_dedup: bool = False,
    batch_id: int = 1,
) -> tuple[LuneString, list[int]]: ...


class ImageTensor:
    @staticmethod
    def from_uniform_ptr(src_ptr: int, src_len: int, batch: int, height: int, width: int) -> ImageTensor: ...
    @staticmethod
    def decode_batch(blobs: Any, max_pixels: int = 67_108_864) -> ImageTensor: ...
    @staticmethod
    def decode_resize_batch(
        blobs: Sequence[bytes],
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = 67_108_864,
    ) -> ImageTensor: ...
    @staticmethod
    def decode_resize_files(
        paths: Sequence[str],
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = 67_108_864,
    ) -> ImageTensor: ...
    @staticmethod
    def decode_resize_into(
        blobs: Sequence[bytes],
        dst_ptr: int,
        dst_len: int,
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = 67_108_864,
    ) -> None: ...
    @staticmethod
    def decode_resize_files_into(
        paths: Sequence[str],
        dst_ptr: int,
        dst_len: int,
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = 67_108_864,
    ) -> None: ...
    def resize(
        self,
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
    ) -> ImageTensor: ...
    def dhash(self) -> list[int]: ...
    def __len__(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def is_uniform(self) -> bool: ...
    @property
    def uniform_shape(self) -> tuple[int, int, int, int] | None: ...
    @property
    def shapes(self) -> list[tuple[int, int, int]]: ...
    @property
    def data_ptr(self) -> int: ...
    def to_bytes(self) -> bytes: ...
    def image_bytes(self, index: int) -> bytes: ...
    def copy_into_ptr(self, dst_ptr: int, dst_len: int) -> None: ...


def inspect_image_headers(blobs: Sequence[bytes]) -> list[tuple[bool, int, int, str]]: ...
def filter_image_headers(
    blobs: Sequence[bytes],
    min_width: int = 1,
    min_height: int = 1,
    max_width: int = 0,
    max_height: int = 0,
    min_aspect: float = 0.0,
    max_aspect: float = 0.0,
) -> list[bool]: ...
def dhash_image_blobs(blobs: Sequence[bytes], max_pixels: int = 67_108_864) -> list[int]: ...
def dhash_hamming(a: int, b: int) -> int: ...
def fused_image_preprocess_cpu(
    src_ptr: int,
    src_len: int,
    dst_ptr: int,
    dst_len: int,
    flip_ptr: int,
    flip_len: int,
    batch: int,
    height: int,
    width: int,
    scale0: float,
    scale1: float,
    scale2: float,
    bias0: float,
    bias1: float,
    bias2: float,
    out_mode: int,
    patch_size: int,
    out_dtype: int,
) -> None: ...
def fused_mixup_cpu(
    src_ptr: int,
    dst_ptr: int,
    nbytes: int,
    batch: int,
    sample_elems: int,
    lam: float,
    dtype_code: int,
) -> None: ...
def fused_cutmix_cpu(
    src_ptr: int,
    dst_ptr: int,
    nbytes: int,
    batch: int,
    channels: int,
    height: int,
    width: int,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    is_nhwc: bool,
    elem_bytes: int,
) -> None: ...
def pack_image_shard(
    path: str,
    blobs: Sequence[bytes],
    labels: Sequence[int],
    max_shorter: int = 0,
    filter: str = "bilinear",
    max_pixels: int = 67_108_864,
) -> int: ...


class ImageShardReader:
    def __init__(self, path: str, preload_ram: bool = True) -> None: ...
    def __len__(self) -> int: ...
    def labels(self) -> list[int]: ...
    def read_resize_into(
        self,
        indices: Sequence[int],
        dst_ptr: int,
        dst_len: int,
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
    ) -> list[int]: ...


__all__ = [
    "ImageShardReader",
    "ImageTensor",
    "LuneReader",
    "LuneString",
    "LuneWriter",
    "MinHashDeduplicator",
    "QualityFilter",
    "StateTracker",
    "StreamCoordinate",
    "StreamDeduplicator",
    "StringTensor",
    "clean_batch_records",
    "clean_single_record",
    "dataloader_cpu_isa",
    "dhash_hamming",
    "dhash_image_blobs",
    "filter_image_headers",
    "fused_pipeline_process_batch",
    "fused_pipeline_process_batch_indexed",
    "inspect_image_headers",
    "is_lune_file",
    "pack_image_shard",
    "serialize_table_to_bytes",
    "suggest_closest_matches",
]
