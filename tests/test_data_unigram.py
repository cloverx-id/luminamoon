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


@pytest.mark.skipif(
    _RawUnigramTokenizer is None,
    reason="UnigramTokenizer requires rebuilt native Rust extension",
)
def test_unigram_regressions_split_digits_bounds_and_offsets() -> None:
    import json

    # 1. split_digits=False must attach metaspace to word starts, not word ends.
    corpus = ["the quick brown fox jumps over the lazy dog"] * 12
    tok_nd = UnigramTokenizer.train(corpus, vocab_size=320, split_digits=False)
    pieces = [tok_nd.id_to_token(i) or "" for i in range(tok_nd.vocab_size)]
    trailing_ms = [p for p in pieces if len(p) > 1 and p.endswith("\u2581")]
    leading_ms = [p for p in pieces if len(p) > 1 and p.startswith("\u2581")]
    assert len(leading_ms) > 0
    assert len(trailing_ms) == 0

    # 2. Out-of-bounds unk_id in HF JSON must be rejected.
    bad_json = json.dumps(
        {
            "version": "1.0",
            "model": {
                "type": "Unigram",
                "unk_id": 999_999,
                "byte_fallback": False,
                "vocab": [["<unk>", 0.0], ["a", -1.0], ["b", -1.0]],
            },
        }
    )
    with pytest.raises(ValueError, match="out of range"):
        UnigramTokenizer.from_json(bad_json)

    # 3. encode_with_offsets spans must stay monotonic across special tokens.
    _, spans = tok_nd.encode_with_offsets("the quick<s>brown")
    for (s0, e0), (s1, e1) in zip(spans, spans[1:]):
        assert s0 <= e0 <= s1 <= e1

    # 4. escape_whitespaces=False must survive HF JSON roundtrip.
    tok_no_esc = UnigramTokenizer.train(
        corpus, vocab_size=320, escape_whitespaces=False, add_dummy_prefix=False
    )
    reloaded = UnigramTokenizer.from_json(tok_no_esc.to_json())
    assert reloaded.decode(reloaded.encode("the quick brown")) == "the quick brown"
