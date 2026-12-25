"""SentencePiece / Unigram LM tokenizer operating directly over `StringTensor` or `str`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ._ffi import UnigramTokenizer as _RawUnigramTokenizer
from .string_tensor import StringTensor


def _require_native() -> Any:
    if _RawUnigramTokenizer is None:
        raise RuntimeError(
            "UnigramTokenizer requires the compiled Rust dataloader extension."
        )
    return _RawUnigramTokenizer


class UnigramTokenizer:
    """High-throughput Rust SentencePiece / Unigram LM tokenizer.

    Supports Double-Array Trie Viterbi DP, Kudo (2018) Forward-Filtering Backward-Sampling
    (FFBS) subword regularization, lossless `<0xXX>` UTF-8 byte fallback, standalone digit
    splitting, `.model` Proto2 and Hugging Face `tokenizer.json` I/O, and EM + Digamma
    vocabulary training directly over `StringTensor`.
    """

    def __init__(self, raw: Any) -> None:
        self._raw: Any = raw

    @classmethod
    def from_spm_model(cls, path: str | Path) -> UnigramTokenizer:
        """Loads a SentencePiece `.model` (Proto2) binary file without external C++ dependencies."""
        return cls(_require_native().from_spm_model_file(str(path)))

    @classmethod
    def from_spm_model_bytes(cls, data: bytes) -> UnigramTokenizer:
        """Loads a SentencePiece `.model` (Proto2) directly from raw bytes."""
        return cls(_require_native().from_spm_model_bytes(bytes(data)))

    @classmethod
    def from_file(cls, path: str | Path) -> UnigramTokenizer:
        """Loads a Hugging Face `tokenizer.json` file with `model.type == 'Unigram'`."""
        return cls(_require_native().from_file(str(path)))

    @classmethod
    def from_json(cls, json_str: str) -> UnigramTokenizer:
        """Loads a Hugging Face `tokenizer.json` string with `model.type == 'Unigram'`."""
        return cls(_require_native().from_json(json_str))

    @classmethod
    def train(
        cls,
        texts: Sequence[str] | StringTensor,
        vocab_size: int = 8000,
        *,
        special_tokens: Sequence[str] | None = None,
        add_dummy_prefix: bool = True,
        remove_extra_whitespaces: bool = False,
        escape_whitespaces: bool = True,
        lowercase: bool = False,
        byte_fallback: bool = True,
        split_digits: bool = True,
    ) -> UnigramTokenizer:
        """Trains a Unigram LM tokenizer using Forward-Backward EM, Digamma M-step, and pruning."""
        raw_cls = _require_native()
        specials = list(special_tokens) if special_tokens is not None else None
        if isinstance(texts, StringTensor):
            return cls(
                raw_cls.train_from_string_tensor(
                    texts._raw,
                    int(vocab_size),
                    special_tokens=specials,
                    add_dummy_prefix=add_dummy_prefix,
                    remove_extra_whitespaces=remove_extra_whitespaces,
                    escape_whitespaces=escape_whitespaces,
                    lowercase=lowercase,
                    byte_fallback=byte_fallback,
                    split_digits=split_digits,
                )
            )
        return cls(
            raw_cls.train_from_texts(
                list(texts),
                int(vocab_size),
                special_tokens=specials,
                add_dummy_prefix=add_dummy_prefix,
                remove_extra_whitespaces=remove_extra_whitespaces,
                escape_whitespaces=escape_whitespaces,
                lowercase=lowercase,
                byte_fallback=byte_fallback,
                split_digits=split_digits,
            )
        )

    @property
    def vocab_size(self) -> int:
        return int(self._raw.vocab_size)

    def token_to_id(self, token: str) -> int | None:
        return self._raw.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self._raw.id_to_token(int(token_id))

    def id_to_score(self, token_id: int) -> float | None:
        return self._raw.id_to_score(int(token_id))

    def to_json(self) -> str:
        """Serializes this tokenizer to a Hugging Face `tokenizer.json` string."""
        return str(self._raw.to_json())

    def to_spm_model_bytes(self) -> bytes:
        """Serializes this tokenizer to a SentencePiece `.model` (Proto2) byte payload."""
        return bytes(self._raw.to_spm_model_bytes())

    def encode(self, text: str) -> list[int]:
        return list(self._raw.encode(text))

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids, spans = self._raw.encode_with_offsets(text)
        return list(ids), [(int(s), int(e)) for s, e in spans]

    def sample_encode(self, text: str, *, alpha: float = 0.1, seed: int = 0) -> list[int]:
        """Samples a subword segmentation via Forward-Filtering Backward-Sampling (FFBS)."""
        return list(self._raw.sample_encode(text, float(alpha), int(seed)))

    def encode_batch(self, texts: Sequence[str] | StringTensor) -> list[list[int]]:
        if isinstance(texts, StringTensor):
            return [list(row) for row in self._raw.encode_string_tensor(texts._raw)]
        return [list(row) for row in self._raw.encode_batch(list(texts))]

    def encode_batch_flat(
        self, texts: Sequence[str] | StringTensor
    ) -> tuple[list[int], list[int]]:
        """Encodes a batch or `StringTensor` in parallel into `(flat_ids, doc_offsets)`."""
        if isinstance(texts, StringTensor):
            flat, offsets = self._raw.encode_string_tensor_flat(texts._raw)
        else:
            flat, offsets = self._raw.encode_batch_flat(list(texts))
        return list(flat), list(offsets)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        return str(self._raw.decode([int(i) for i in ids], skip_special_tokens))

    def decode_batch(
        self, batches: Sequence[Sequence[int]], *, skip_special_tokens: bool = True
    ) -> list[str]:
        nested = [[int(i) for i in row] for row in batches]
        return list(self._raw.decode_batch(nested, skip_special_tokens))

    def decode_flat_to_string_tensor(
        self,
        flat_ids: Sequence[int],
        offsets: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> StringTensor:
        """Decodes flat token IDs and offsets in parallel directly into a `StringTensor`."""
        raw_st = self._raw.decode_flat_to_string_tensor(
            [int(i) for i in flat_ids],
            [int(o) for o in offsets],
            skip_special_tokens,
        )
        return StringTensor(raw_st)


__all__ = ["UnigramTokenizer"]
