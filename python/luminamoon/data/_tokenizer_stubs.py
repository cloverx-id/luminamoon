from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._stubs import LuneString


class UnigramTokenizer:
    @staticmethod
    def from_spm_model_file(path: str) -> UnigramTokenizer: ...
    @staticmethod
    def from_spm_model_bytes(data: bytes) -> UnigramTokenizer: ...
    @staticmethod
    def from_file(path: str) -> UnigramTokenizer: ...
    @staticmethod
    def from_json(json_str: str) -> UnigramTokenizer: ...
    @staticmethod
    def train_from_texts(
        texts: Sequence[str],
        vocab_size: int,
        special_tokens: Sequence[str] | None = None,
        add_dummy_prefix: bool = True,
        remove_extra_whitespaces: bool = False,
        escape_whitespaces: bool = True,
        lowercase: bool = False,
        byte_fallback: bool = True,
        split_digits: bool = True,
    ) -> UnigramTokenizer: ...
    @staticmethod
    def train_from_string_tensor(
        tensor: LuneString,
        vocab_size: int,
        special_tokens: Sequence[str] | None = None,
        add_dummy_prefix: bool = True,
        remove_extra_whitespaces: bool = False,
        escape_whitespaces: bool = True,
        lowercase: bool = False,
        byte_fallback: bool = True,
        split_digits: bool = True,
    ) -> UnigramTokenizer: ...
    @property
    def vocab_size(self) -> int: ...
    def token_to_id(self, token: str) -> int | None: ...
    def id_to_token(self, id: int) -> str | None: ...
    def id_to_score(self, id: int) -> float | None: ...
    def to_json(self) -> str: ...
    def to_spm_model_bytes(self) -> bytes: ...
    def encode(self, text: str) -> list[int]: ...
    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]: ...
    def sample_encode(self, text: str, alpha: float = 0.1, seed: int = 0) -> list[int]: ...
    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]: ...
    def encode_batch_flat(self, texts: Sequence[str]) -> tuple[list[int], list[int]]: ...
    def encode_string_tensor(self, tensor: LuneString) -> list[list[int]]: ...
    def encode_string_tensor_flat(self, tensor: LuneString) -> tuple[list[int], list[int]]: ...
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...
    def decode_batch(self, batches: Sequence[Sequence[int]], skip_special_tokens: bool = True) -> list[str]: ...
    def decode_flat_to_string_tensor(
        self, flat_ids: Sequence[int], offsets: Sequence[int], skip_special_tokens: bool = True
    ) -> LuneString: ...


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
        texts: Sequence[str] | LuneString,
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
    def encode_batch(self, texts: Sequence[str] | LuneString) -> list[list[int]]: ...
    def encode_batch_buffer(self, texts: Sequence[str] | LuneString) -> EncodedTokenBuffer: ...
    def encode_batch_flat(self, texts: Sequence[str] | LuneString) -> tuple[bytes, list[int]]: ...
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str: ...
    def decode_batch(
        self, batches: Sequence[Sequence[int]], skip_special_tokens: bool = False
    ) -> list[str]: ...
    def decode_flat_bytes(
        self,
        tokens_bytes: Any,
        offsets: Sequence[int],
        skip_special_tokens: bool = False,
    ) -> LuneString: ...


__all__ = [
    "EncodedTokenBuffer",
    "FastBPETokenizer",
    "UnigramTokenizer",
]
