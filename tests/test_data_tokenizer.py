from __future__ import annotations

import numpy as np
import pytest
import torch

import luminamoon.data as lm_data
from luminamoon.data import FastBPETokenizer, StringTensor


def test_fast_bpe_exact_parity_with_hf_tokenizers() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    corpus = [
        "The quick brown fox jumps over the lazy dog! Don't stop believing, it's 2026.",
        "def forward(self, x): return self.proj(x * 0.5) + self.bias\n",
        "   Leading spaces   and\tmultiple\n\nnewlines with numbers 1234567890.",
        "Unicode text: halo dunia, café, naïve, 日本語, and symbols @#$%^&*()!",
    ] * 40

    hf = Tokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=1024,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|pad|>"],
    )
    hf.train_from_iterator(corpus, trainer=trainer)

    fast = FastBPETokenizer.from_hf_tokenizer(hf)
    assert hasattr(lm_data, "FastBPETokenizer")
    assert fast.vocab_size == hf.get_vocab_size()
    assert fast.token_to_id("<|endoftext|>") == hf.token_to_id("<|endoftext|>")

    test_cases = [
        "The quick brown fox jumps over the lazy dog!",
        "Don't stop believing, we're here and it's 2026.",
        "def forward(self, x): return self.proj(x * 0.5) + self.bias\n",
        "   Leading spaces   and\n\nnewlines 12345.",
        "<|endoftext|>Hello world!<|pad|>",
        "Unicode: café naïve",
        "",
    ]
    for s in test_cases:
        expected = hf.encode(s).ids
        got = fast.encode(s)
        assert got == expected, f"Mismatch on {s!r}: got={got}, expected={expected}"
        assert fast.decode(got) == s

    # Zero-copy StringTensor batch encoding & flat NumPy / PyTorch export.
    st = StringTensor.from_list(test_cases)
    batch_ids = fast.encode_batch(st)
    assert batch_ids == [hf.encode(s).ids for s in test_cases]
    assert fast.decode_batch(batch_ids) == test_cases

    np_toks, np_offs = fast.encode_batch_to_numpy(st)
    assert np_toks.dtype == np.uint32
    assert len(np_offs) == len(test_cases) + 1
    for i, expected_ids in enumerate(batch_ids):
        assert np_toks[np_offs[i] : np_offs[i + 1]].tolist() == expected_ids

    th_toks, th_offs = fast.encode_batch_to_torch(st, dtype=torch.int64)
    assert th_toks.dtype == torch.int64
    assert th_offs.tolist() == np_offs.tolist()
    assert th_toks.tolist() == np_toks.tolist()

    # Zero-copy flat decode directly into StringTensor (both NumPy & PyTorch).
    dec_st_np = fast.decode_flat(np_toks, np_offs)
    assert dec_st_np.to_list() == test_cases
    dec_st_th = fast.decode_flat(th_toks, th_offs)
    assert dec_st_th.to_list() == test_cases

    # skip_special_tokens strips <|endoftext|> and <|pad|>.
    sp_ids = fast.encode("<|endoftext|>Hello world!<|pad|>")
    assert fast.decode(sp_ids, skip_special_tokens=True) == "Hello world!"
    assert fast.decode_flat(np_toks, np_offs, skip_special_tokens=True).to_list()[4] == "Hello world!"


def test_fast_bpe_nfkc_hex_byte_fallback_bos_eos_and_long_piece() -> None:
    # Build a minimal vocab using `<0x00>..<0xFF>` hex byte fallback tokens + BOS/EOS.
    vocab = [(f"<0x{b:02X}>".encode("ascii"), b) for b in range(256)]
    specials = [("<s>", 256), ("</s>", 257)]
    tok = FastBPETokenizer.from_parts(
        vocab,
        [],
        special_tokens=specials,
        pretokenizer="byte_level",
        normalizer="nfkc",
        lowercase=True,
        byte_fallback=True,
        bos_id=256,
        eos_id=257,
    )

    # Fullwidth ASCII + uppercase -> NFKC + lowercase -> ASCII bytes wrapped in BOS/EOS.
    ids = tok.encode("ＦＯＯ ＢＡＲ")
    assert ids[0] == 256 and ids[-1] == 257
    assert tok.decode(ids, skip_special_tokens=True) == "foo bar"

    # Non-ASCII UTF-8 bytes roundtrip via <0xNN> hex byte fallback with zero dropped bytes.
    utf8_ids = tok.encode("café")
    assert tok.decode(utf8_ids, skip_special_tokens=True) == "café"

    # Long unsplit piece (>2048 bytes) completes linearly without quadratic stall.
    long_blob = "a" * 5000
    long_ids = tok.encode(long_blob)
    assert len(long_ids) == 5002  # BOS + 5000 + EOS
    assert tok.decode(long_ids, skip_special_tokens=True) == long_blob


def test_fast_bpe_default_standalone_digits_and_punctuation() -> None:
    # Even when merges exist for multi-digit ("12") or multi-punct ("!!"),
    # default split_digits=True & split_punctuation=True keeps every digit and punctuation mark standalone.
    vocab = [(bytes([b]), b) for b in range(256)] + [(b"12", 256), (b"!!", 257), (b"ok", 258)]
    merges = [(ord("1"), ord("2"), 256), (ord("!"), ord("!"), 257), (ord("o"), ord("k"), 258)]
    tok = FastBPETokenizer.from_parts(vocab, merges)

    ids = tok.encode("ok:12!!")
    tokens = [tok.id_to_token(i) for i in ids]
    assert tokens == ["ok", ":", "1", "2", "!", "!"]
    assert tok.decode(ids) == "ok:12!!"

    # Disabling both allows those merges to fire.
    tok_merged = FastBPETokenizer.from_parts(
        vocab, merges, split_digits=False, split_punctuation=False
    )
    merged_tokens = [tok_merged.id_to_token(i) for i in tok_merged.encode("ok:12!!")]
    assert "12" in merged_tokens and "!!" in merged_tokens
