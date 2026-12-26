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
    def filter_batch(self, texts: StringTensor) -> StringTensor: ...
    @overload
    def filter_batch(self, texts: Sequence[str]) -> list[str]: ...
    def filter_batch(self, texts: Sequence[str] | StringTensor) -> list[str] | StringTensor: ...
    def filter_flags(self, texts: Sequence[str] | StringTensor) -> list[bool]: ...


class MinHashDeduplicator:
    def __init__(
        self,
        threshold: float = 0.85,
        k_shingle: int = 5,
        num_perm: int = 64,
    ) -> None: ...
    def is_unique(self, text: str) -> bool: ...
    @overload
    def filter_batch(self, texts: StringTensor) -> StringTensor: ...
    @overload
    def filter_batch(self, texts: Sequence[str]) -> list[str]: ...
    def filter_batch(self, texts: Sequence[str] | StringTensor) -> list[str] | StringTensor: ...
    def similarity(self, text_a: str, text_b: str) -> float: ...
    def num_bands(self) -> int: ...
    def rows_per_band(self) -> int: ...
    def count(self) -> int: ...
    def clear(self) -> None: ...


class StringTensor:
    @staticmethod
    def from_list(strings: Sequence[str]) -> StringTensor: ...
    @staticmethod
    def from_gpu_buffers(offsets: Sequence[int], payload: bytes) -> StringTensor: ...
    @staticmethod
    def from_arrow(obj: Any) -> StringTensor: ...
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
    def filter_by_length(self, min_len: int, max_len: int | None = None) -> StringTensor: ...
    def filter_by_prefix(self, prefix: str) -> StringTensor: ...
    def hash_all(self) -> list[int]: ...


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
    records: Sequence[str] | StringTensor,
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
) -> StringTensor: ...
def fused_pipeline_process_batch_indexed(
    records: Sequence[str] | StringTensor,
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
) -> tuple[StringTensor, list[int]]: ...


class EncodedTokenBuffer:
    def __len__(self) -> int: ...
    @property
    def offsets(self) -> list[int]: ...
    @property
    def data_ptr(self) -> int: ...
    def to_bytes(self) -> bytes: ...


class FastBPETokenizer:
    @staticmethod
    def from_file(
        path: str,
        normalizer: str | None = None,
        lowercase: bool | None = None,
        byte_fallback: bool = True,
        split_digits: bool | None = None,
        split_punctuation: bool | None = None,
    ) -> FastBPETokenizer: ...
    @staticmethod
    def from_json(
        json_str: str,
        normalizer: str | None = None,
        lowercase: bool | None = None,
        byte_fallback: bool = True,
        split_digits: bool | None = None,
        split_punctuation: bool | None = None,
    ) -> FastBPETokenizer: ...
    @staticmethod
    def from_parts(
        vocab: Sequence[tuple[bytes, int]],
        merges: Sequence[tuple[int, int, int]],
        special_tokens: Sequence[tuple[str, int]] | None = None,
        pretokenizer: str = "byte_level",
        normalizer: str = "none",
        lowercase: bool = False,
        add_prefix_space: bool = False,
        byte_fallback: bool = True,
        split_digits: bool = True,
        split_punctuation: bool = True,
        unk_id: int | None = None,
        bos_id: int | None = None,
        eos_id: int | None = None,
    ) -> FastBPETokenizer: ...
    @staticmethod
    def from_tiktoken_file(
        path: str,
        special_tokens: Sequence[tuple[str, int]] | None = None,
        pretokenizer: str = "digit3",
        normalizer: str = "none",
        lowercase: bool = False,
        split_digits: bool = False,
        split_punctuation: bool = False,
    ) -> FastBPETokenizer: ...
    @staticmethod
    def from_tiktoken_str(
        content: str,
        special_tokens: Sequence[tuple[str, int]] | None = None,
        pretokenizer: str = "digit3",
        normalizer: str = "none",
        lowercase: bool = False,
        split_digits: bool = False,
        split_punctuation: bool = False,
    ) -> FastBPETokenizer: ...
    @staticmethod
    def train(
        texts: Sequence[str] | StringTensor,
        vocab_size: int,
        min_frequency: int = 2,
        special_tokens: Sequence[str] | None = None,
        pretokenizer: str = "byte_level",
        normalizer: str = "none",
        lowercase: bool = False,
        add_prefix_space: bool = False,
        split_digits: bool = True,
        split_punctuation: bool = True,
        superbpe_transition_vocab: int | None = None,
    ) -> FastBPETokenizer: ...
    def to_json(self) -> str: ...
    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]: ...
    @property
    def vocab_size(self) -> int: ...
    def token_to_id(self, token: str) -> int | None: ...
    def id_to_token(self, id: int) -> str | None: ...
    def encode(self, text: str) -> list[int]: ...
    def encode_batch(self, texts: Sequence[str] | StringTensor) -> list[list[int]]: ...
    def encode_batch_buffer(self, texts: Sequence[str] | StringTensor) -> EncodedTokenBuffer: ...
    def encode_batch_flat(self, texts: Sequence[str] | StringTensor) -> tuple[bytes, list[int]]: ...
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str: ...
    def decode_batch(
        self, batches: Sequence[Sequence[int]], skip_special_tokens: bool = False
    ) -> list[str]: ...
    def decode_flat_ptr(
        self,
        tokens_ptr: int,
        n_tokens: int,
        offsets: Sequence[int],
        skip_special_tokens: bool = False,
    ) -> StringTensor: ...


__all__ = [
    "FastBPETokenizer",
    "MinHashDeduplicator",
    "QualityFilter",
    "StateTracker",
    "StreamCoordinate",
    "StreamDeduplicator",
    "StringTensor",
    "clean_batch_records",
    "clean_single_record",
    "dataloader_cpu_isa",
    "fused_pipeline_process_batch",
    "fused_pipeline_process_batch_indexed",
    "serialize_table_to_bytes",
    "suggest_closest_matches",
]
