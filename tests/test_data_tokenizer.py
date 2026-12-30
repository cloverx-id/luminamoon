from __future__ import annotations

import numpy as np
import pytest
import torch

import luminamoon.data as lm_data
from luminamoon.data import FastBPETokenizer, LuneString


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

    # Zero-copy LuneString batch encoding & flat NumPy / PyTorch export.
    st = LuneString.from_list(test_cases)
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

    # Zero-copy flat decode directly into LuneString (both NumPy & PyTorch).
    dec_st_np = fast.decode_flat(np_toks, np_offs)
    assert isinstance(dec_st_np, LuneString)
    assert dec_st_np.to_list() == test_cases
    dec_st_th = fast.decode_flat(th_toks, th_offs)
    assert isinstance(dec_st_th, LuneString)
    assert dec_st_th.to_list() == test_cases
