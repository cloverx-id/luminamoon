from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._ffi import FastBPETokenizer as _RawFastBPETokenizer
from .lune_string import LuneString

if TYPE_CHECKING:
    import numpy as np
    import torch


class FastBPETokenizer:
    """Rust Byte-Level BPE tokenizer operating directly over `LuneString` or `str`.

    Supports optional Unicode normalization (`nfc`, `nfkc`, `nfd`, `nfkd`, `lowercase`) with a
    zero-allocation ASCII fast path, hex byte fallback (`<0x00>..<0xFF>`), special-token filtering
    on decode, and flat contiguous NumPy/PyTorch token export.
    """

    def __init__(self, raw: Any) -> None:
        self._raw: Any = raw

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        normalizer: str | None = None,
        lowercase: bool | None = None,
        byte_fallback: bool = True,
        split_digits: bool | None = None,
        split_punctuation: bool | None = None,
    ) -> FastBPETokenizer:
        """Loads a Hugging Face `tokenizer.json` file (auto-detecting normalizer/split flags when `None`)."""
        if _RawFastBPETokenizer is None:
            raise RuntimeError("FastBPETokenizer requires the native Rust extension.")
        return cls(
            _RawFastBPETokenizer.from_file(
                str(path),
                normalizer=normalizer,
                lowercase=lowercase,
                byte_fallback=byte_fallback,
                split_digits=split_digits,
                split_punctuation=split_punctuation,
            )
        )

    @classmethod
    def from_json(
        cls,
        json_str: str,
        *,
        normalizer: str | None = None,
        lowercase: bool | None = None,
        byte_fallback: bool = True,
        split_digits: bool | None = None,
        split_punctuation: bool | None = None,
    ) -> FastBPETokenizer:
        """Loads a Hugging Face `tokenizer.json` payload from a JSON string."""
        if _RawFastBPETokenizer is None:
            raise RuntimeError("FastBPETokenizer requires the native Rust extension.")
        return cls(
            _RawFastBPETokenizer.from_json(
                json_str,
                normalizer=normalizer,
                lowercase=lowercase,
                byte_fallback=byte_fallback,
                split_digits=split_digits,
                split_punctuation=split_punctuation,
            )
        )

    @classmethod
    def from_hf_tokenizer(
        cls,
        hf_tokenizer: Any,
        *,
        normalizer: str | None = None,
        lowercase: bool | None = None,
        byte_fallback: bool = True,
        split_digits: bool | None = None,
        split_punctuation: bool | None = None,
    ) -> FastBPETokenizer:
        """Converts an in-memory Hugging Face `tokenizers.Tokenizer` or `PreTrainedTokenizerFast`."""
        backend = getattr(hf_tokenizer, "backend_tokenizer", hf_tokenizer)
        if not hasattr(backend, "to_str"):
            raise TypeError("Expected a Hugging Face `tokenizers.Tokenizer` or `PreTrainedTokenizerFast`")
        return cls.from_json(
            backend.to_str(),
            normalizer=normalizer,
            lowercase=lowercase,
            byte_fallback=byte_fallback,
            split_digits=split_digits,
            split_punctuation=split_punctuation,
        )

    @classmethod
    def from_parts(
        cls,
        vocab: Sequence[tuple[bytes, int]],
        merges: Sequence[tuple[int, int, int]],
        *,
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
    ) -> FastBPETokenizer:
        """Constructs a tokenizer from raw byte vocabulary, ranked merges, and optional configuration.

        By default `split_digits=True` and `split_punctuation=True` isolate individual ASCII digits
        and punctuation marks as standalone tokens.
        """
        if _RawFastBPETokenizer is None:
            raise RuntimeError("FastBPETokenizer requires the native Rust extension.")
        return cls(
            _RawFastBPETokenizer.from_parts(
                list(vocab),
                list(merges),
                special_tokens=list(special_tokens) if special_tokens is not None else None,
                pretokenizer=pretokenizer,
                normalizer=normalizer,
                lowercase=lowercase,
                add_prefix_space=add_prefix_space,
                byte_fallback=byte_fallback,
                split_digits=split_digits,
                split_punctuation=split_punctuation,
                unk_id=unk_id,
                bos_id=bos_id,
                eos_id=eos_id,
            )
        )

    @classmethod
    def from_tiktoken_file(
        cls,
        path: str | Path,
        *,
        special_tokens: Sequence[tuple[str, int]] | None = None,
        pretokenizer: str = "digit3",
        normalizer: str = "none",
        lowercase: bool = False,
        split_digits: bool = False,
        split_punctuation: bool = False,
    ) -> FastBPETokenizer:
        """Loads an OpenAI `.tiktoken` base64 rank file directly in Rust."""
        if _RawFastBPETokenizer is None:
            raise RuntimeError("FastBPETokenizer requires the native Rust extension.")
        return cls(
            _RawFastBPETokenizer.from_tiktoken_file(
                str(path),
                special_tokens=list(special_tokens) if special_tokens is not None else None,
                pretokenizer=pretokenizer,
                normalizer=normalizer,
                lowercase=lowercase,
                split_digits=split_digits,
                split_punctuation=split_punctuation,
            )
        )

    @classmethod
    def from_tiktoken_str(
        cls,
        content: str,
        *,
        special_tokens: Sequence[tuple[str, int]] | None = None,
        pretokenizer: str = "digit3",
        normalizer: str = "none",
        lowercase: bool = False,
        split_digits: bool = False,
        split_punctuation: bool = False,
    ) -> FastBPETokenizer:
        """Loads `.tiktoken` base64 rank lines from a string."""
        if _RawFastBPETokenizer is None:
            raise RuntimeError("FastBPETokenizer requires the native Rust extension.")
        return cls(
            _RawFastBPETokenizer.from_tiktoken_str(
                content,
                special_tokens=list(special_tokens) if special_tokens is not None else None,
                pretokenizer=pretokenizer,
                normalizer=normalizer,
                lowercase=lowercase,
                split_digits=split_digits,
                split_punctuation=split_punctuation,
            )
        )

    @classmethod
    def train(
        cls,
        texts: Sequence[str] | LuneString,
        vocab_size: int,
        *,
        min_frequency: int = 2,
        special_tokens: Sequence[str] | None = None,
        pretokenizer: str = "byte_level",
        normalizer: str = "none",
        lowercase: bool = False,
        add_prefix_space: bool = False,
        split_digits: bool = True,
        split_punctuation: bool = True,
        superbpe_transition_vocab: int | None = None,
    ) -> FastBPETokenizer:
        """Trains a Byte-Level BPE (or two-stage SuperBPE) tokenizer in Rust + Rayon from a `LuneString` or strings."""
        if _RawFastBPETokenizer is None:
            raise RuntimeError("FastBPETokenizer requires the native Rust extension.")
        target = texts._raw if isinstance(texts, LuneString) else texts
        return cls(
            _RawFastBPETokenizer.train(
                target,
                int(vocab_size),
                min_frequency=int(min_frequency),
                special_tokens=list(special_tokens) if special_tokens is not None else None,
                pretokenizer=pretokenizer,
                normalizer=normalizer,
                lowercase=lowercase,
                add_prefix_space=add_prefix_space,
                split_digits=split_digits,
                split_punctuation=split_punctuation,
                superbpe_transition_vocab=superbpe_transition_vocab,
            )
        )

    def to_json(self) -> str:
        """Serializes this tokenizer to a Hugging Face-compatible `tokenizer.json` string."""
        return self._raw.to_json()

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Encodes `text` returning `(token_ids, [(start_byte, end_byte), ...])` UTF-8 byte spans over the normalized/prefixed text stream."""
        return self._raw.encode_with_offsets(text)

    @property
    def vocab_size(self) -> int:
        return self._raw.vocab_size

    def token_to_id(self, token: str) -> int | None:
        return self._raw.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self._raw.id_to_token(int(token_id))

    def encode(self, text: str) -> list[int]:
        return self._raw.encode(text)

    def encode_batch(self, texts: Sequence[str] | LuneString) -> list[list[int]]:
        """Tokenizes a `LuneString` (zero-copy in Rust Rayon) or sequence of strings."""
        target = texts._raw if isinstance(texts, LuneString) else texts
        return self._raw.encode_batch(target)

    def encode_batch_flat(self, texts: Sequence[str] | LuneString) -> tuple[bytes, list[int]]:
        """Tokenizes directly into `(raw_uint32_bytes, offsets)` with zero Python `int` allocation per token."""
        target = texts._raw if isinstance(texts, LuneString) else texts
        return self._raw.encode_batch_flat(target)

    def encode_batch_to_numpy(
        self,
        texts: Sequence[str] | LuneString,
        *,
        copy: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tokenizes directly into flat `(tokens_u32, offsets_i64)` NumPy arrays (zero-copy when `copy=False`)."""
        import numpy as np

        target = texts._raw if isinstance(texts, LuneString) else texts
        if hasattr(self._raw, "encode_batch_buffer"):
            buf = self._raw.encode_batch_buffer(target)
            tokens = np.asarray(buf)
            if copy:
                tokens = tokens.copy()
            return tokens, np.asarray(buf.offsets, dtype=np.int64)
        raw, offsets = self.encode_batch_flat(texts)
        tokens = np.frombuffer(raw, dtype=np.uint32).copy()
        return tokens, np.asarray(offsets, dtype=np.int64)

    def encode_batch_to_torch(
        self,
        texts: Sequence[str] | LuneString,
        *,
        dtype: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenizes directly into flat `(tokens, offsets)` PyTorch tensors (`int32` or `int64`)."""
        import torch

        if dtype is None:
            dtype = torch.int32
        target = texts._raw if isinstance(texts, LuneString) else texts
        if hasattr(self._raw, "encode_batch_buffer"):
            import numpy as np

            buf = self._raw.encode_batch_buffer(target)
            arr = np.asarray(buf).view(np.int32)
            t_i32 = torch.from_numpy(arr.copy()) if len(arr) > 0 else torch.empty((0,), dtype=torch.int32)
            tokens = t_i32 if dtype == torch.int32 else t_i32.to(dtype)
            return tokens, torch.tensor(buf.offsets, dtype=torch.int64)
        raw, offsets = self.encode_batch_flat(texts)
        if len(raw) == 0:
            tokens = torch.empty((0,), dtype=dtype)
        else:
            t_i32 = torch.frombuffer(bytearray(raw), dtype=torch.int32)
            tokens = t_i32 if dtype == torch.int32 else t_i32.to(dtype)
        return tokens, torch.tensor(offsets, dtype=torch.int64)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        return self._raw.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def decode_batch(
        self,
        batches: Sequence[Sequence[int]],
        *,
        skip_special_tokens: bool = False,
    ) -> list[str]:
        return self._raw.decode_batch(
            [list(b) for b in batches],
            skip_special_tokens=skip_special_tokens,
        )

    def decode_flat(
        self,
        tokens: Any,
        offsets: Sequence[int] | Any,
        *,
        skip_special_tokens: bool = False,
    ) -> LuneString:
        """Parallel decode from flat `uint32`/`int32` NumPy or PyTorch tokens into a `LuneString`."""
        import numpy as np
        off_list = [int(x) for x in offsets]
        if hasattr(tokens, "detach") and hasattr(tokens, "cpu"):
            import torch

            t = tokens.detach().cpu()
            if t.dtype not in (torch.int32, torch.uint32):
                t = t.to(torch.int32)
            raw_bytes = np.ascontiguousarray(t.contiguous().numpy()).astype("<u4", copy=False).tobytes()
            return LuneString(
                self._raw.decode_flat_bytes(
                    raw_bytes, off_list, skip_special_tokens=skip_special_tokens
                )
            )
        raw_bytes = np.ascontiguousarray(tokens, dtype="<u4").tobytes()
        return LuneString(
            self._raw.decode_flat_bytes(
                raw_bytes, off_list, skip_special_tokens=skip_special_tokens
            )
        )

    def __repr__(self) -> str:
        return repr(self._raw)


__all__ = ["FastBPETokenizer"]
