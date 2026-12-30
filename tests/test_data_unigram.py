"""Tests for `luminamoon.data.UnigramTokenizer` (SentencePiece / Unigram LM)."""

from __future__ import annotations

import pytest

from luminamoon.data import LuneString, UnigramTokenizer
from luminamoon.data._ffi import UnigramTokenizer as _RawUnigramTokenizer


def test_unigram_export_surface() -> None:
    assert UnigramTokenizer is not None
    for method in (
        "from_spm_model",
        "from_spm_model_bytes",
        "from_file",
        "from_json",
        "train",
        "encode",
        "encode_with_offsets",
        "sample_encode",
        "encode_batch",
        "encode_batch_flat",
        "decode",
        "decode_batch",
        "decode_flat_to_lune_string",
        "to_json",
        "to_spm_model_bytes",
    ):
        assert hasattr(UnigramTokenizer, method), f"missing {method}"


@pytest.mark.skipif(
    _RawUnigramTokenizer is None,
    reason="UnigramTokenizer requires rebuilt native Rust extension",
)
def test_unigram_train_roundtrip_proto_json_and_ffbs() -> None:
    corpus = [
        "the quick brown fox jumps over the lazy dog",
        "sentencepiece unigram language model trains with expectation maximization",
        "multilingual 2026 test \U0001f680 日本語",
    ]
    st = LuneString.from_list(corpus)
    tok = UnigramTokenizer.train(st, vocab_size=340, special_tokens=["<pad>"])
    assert tok.vocab_size <= 340

    flat, offsets = tok.encode_batch_flat(st)
    dec = tok.decode_flat_to_lune_string(flat, offsets, skip_special_tokens=True)
    assert isinstance(dec, LuneString)
    assert dec.to_list() == corpus

    # Proto2 .model & HF tokenizer.json roundtrip
    tok_proto = UnigramTokenizer.from_spm_model_bytes(tok.to_spm_model_bytes())
    assert tok_proto.encode(corpus[2]) == tok.encode(corpus[2])
    tok_json = UnigramTokenizer.from_json(tok.to_json())
    assert tok_json.decode(tok_json.encode(corpus[2])) == corpus[2]

    # FFBS subword regularization preserves lossless decode
    sampled = tok.sample_encode(corpus[0], alpha=0.5, seed=7)
    assert tok.decode(sampled) == corpus[0]
