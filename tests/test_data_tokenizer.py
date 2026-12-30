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

    # Flat decode directly into LuneString (both NumPy & PyTorch).
    dec_st_np = fast.decode_flat(np_toks, np_offs)
    assert isinstance(dec_st_np, LuneString)
    assert dec_st_np.to_list() == test_cases
    dec_st_th = fast.decode_flat(th_toks, th_offs)
    assert isinstance(dec_st_th, LuneString)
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


def test_fast_bpe_rust_trainer_json_roundtrip_tiktoken_and_offsets() -> None:
    import base64

    docs = [
        "Lumina Moon fast tokenizer trains directly on LuneString! 2026.",
        "def forward(self, x): return x * 0.5 + 1.0",
    ] * 50
    st = LuneString.from_list(docs)
    trained = FastBPETokenizer.train(
        st,
        vocab_size=320,
        min_frequency=2,
        special_tokens=["<|eos|>"],
    )
    assert trained.vocab_size <= 320
    assert trained.token_to_id("<|eos|>") is not None

    sample = "Lumina Moon: 2026!<|eos|>"
    ids = trained.encode(sample)
    assert trained.decode(ids) == sample
    assert trained.decode(ids, skip_special_tokens=True) == "Lumina Moon: 2026!"

    # Export to HF tokenizer.json and reload with identical encoding.
    exported_json = trained.to_json()
    reloaded = FastBPETokenizer.from_json(exported_json)
    assert reloaded.encode(sample) == ids

    # Byte-offset mapping matches UTF-8 slices.
    off_ids, spans = trained.encode_with_offsets(sample)
    assert off_ids == ids
    raw_utf8 = sample.encode("utf-8")
    reconstructed = b"".join(raw_utf8[s:e] for s, e in spans)
    assert reconstructed == raw_utf8

    # OpenAI .tiktoken base64 rank loader with automatic merge reconstruction.
    lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    lines.append(f"{base64.b64encode(b'hi').decode('ascii')} 256")
    lines.append(f"{base64.b64encode(b'gh').decode('ascii')} 257")
    lines.append(f"{base64.b64encode(b'high').decode('ascii')} 258")
    tik = FastBPETokenizer.from_tiktoken_str(
        "\n".join(lines),
        special_tokens=[("<|end|>", 259)],
    )
    assert tik.encode("high<|end|>") == [258, 259]
    assert tik.decode([258, 259], skip_special_tokens=True) == "high"

    # Multi-split tiktoken merge parity (bc=256, ab=260, cd=270, abc=280, abcd=300 -> "abcd" == [300]).
    multi_lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    for raw, r in [(b"bc", 256), (b"ab", 260), (b"cd", 270), (b"abc", 280), (b"abcd", 300)]:
        multi_lines.append(f"{base64.b64encode(raw).decode('ascii')} {r}")
    tik_multi = FastBPETokenizer.from_tiktoken_str("\n".join(multi_lines))
    assert tik_multi.encode("abcd") == [300]

    # encode_with_offsets matches encode under normalization/lowercase/add_prefix_space and unk_id.
    vocab_norm = [(bytes([b]), b) for b in range(256) if b != ord("z")] + [(b"<unk>", 256)]
    tok_norm = FastBPETokenizer.from_parts(
        vocab_norm, [], normalizer="nfkc", lowercase=True, add_prefix_space=True, unk_id=256
    )
    norm_ids, norm_spans = tok_norm.encode_with_offsets("ＦＯＯ")
    assert norm_ids == tok_norm.encode("ＦＯＯ")
    assert len(norm_ids) == len(norm_spans)
    unk_ids, unk_spans = FastBPETokenizer.from_parts(
        vocab_norm, [], unk_id=256, split_digits=False, split_punctuation=False
    ).encode_with_offsets("azb")
    assert unk_ids == [ord("a"), 256, ord("b")]
    assert unk_spans == [(0, 1), (1, 2), (2, 3)]

    # to_json() roundtrip preserves spaced special tokens (no dup IDs), digit3, and pretokenizer=none.
    import json

    tok_sp = FastBPETokenizer.from_parts(
        [(bytes([b]), b) for b in range(256)] + [(b"12", 256), (b"34", 257), (b"1234", 258)],
        [(ord("1"), ord("2"), 256), (ord("3"), ord("4"), 257), (256, 257, 258)],
        special_tokens=[("<|end of text|>", 259)],
        pretokenizer="digit3",
        split_digits=False,
        split_punctuation=False,
    )
    exported = json.loads(tok_sp.to_json())
    ids_seen = list(exported["model"]["vocab"].values())
    assert ids_seen.count(259) == 1
    reloaded_d3 = FastBPETokenizer.from_json(tok_sp.to_json())
    assert reloaded_d3.encode("1234") == tok_sp.encode("1234") == [256, 51, 52]

    tok_none = FastBPETokenizer.from_parts(
        [(bytes([b]), b) for b in range(256)] + [(b"a b", 256)],
        [],
        pretokenizer="none",
        split_digits=True,
    )
    reloaded_none = FastBPETokenizer.from_json(tok_none.to_json())
    assert reloaded_none.encode("a b") == tok_none.encode("a b")


def test_fast_bpe_superbpe_two_stage_curriculum_and_json_roundtrip() -> None:
    docs = [
        "by the way, the neural network processes data in parallel\n",
        "in order to improve compression ratio for large language models\n",
    ] * 80
    st = LuneString.from_list(docs)
    std_tok = FastBPETokenizer.train(st, vocab_size=512, min_frequency=2)
    sup_tok = FastBPETokenizer.train(
        st,
        vocab_size=512,
        min_frequency=2,
        superbpe_transition_vocab=384,
    )
    sample = "by the way, the neural network processes data in parallel\n"
    std_ids = std_tok.encode(sample)
    sup_ids = sup_tok.encode(sample)
    assert len(sup_ids) < len(std_ids)
    assert sup_tok.decode(sup_ids) == sample
    reloaded = FastBPETokenizer.from_json(sup_tok.to_json())
    assert reloaded.encode(sample) == sup_ids


def test_fast_bpe_safety_and_pretokenizer_regressions() -> None:
    vocab = [(bytes([b]), b) for b in range(256)] + [(b"34", 256), (b"\n\n", 257)]
    merges = [(ord("3"), ord("4"), 256), (ord("\n"), ord("\n"), 257)]

    # Empty special token must be rejected instead of looping forever.
    with pytest.raises(ValueError, match="empty"):
        FastBPETokenizer.from_parts(vocab, merges, special_tokens=[("", 300)])

    # Empty vocab must report vocab_size == 0.
    empty_tok = FastBPETokenizer.from_parts([], [])
    assert empty_tok.vocab_size == 0

    # Sparse huge vocab ID must be rejected instead of causing OOM allocation.
    with pytest.raises(ValueError, match="dense span limit"):
        FastBPETokenizer.from_parts([(b"a", 0), (b"b", 100_000)], [])

    # 3-digit splitting must apply even after a leading space, in O(N) time.
    llama_tok = FastBPETokenizer.from_parts(
        vocab, merges, pretokenizer="llama3", split_digits=False, split_punctuation=False
    )
    assert llama_tok.encode("123456") == [49, 50, 51, 52, 53, 54]
    assert llama_tok.encode(" 123456") == [32, 49, 50, 51, 52, 53, 54]

    # Byte-level multi-whitespace before non-whitespace must leave the trailing newline separate.
    gpt2_tok = FastBPETokenizer.from_parts(
        vocab, merges, pretokenizer="gpt2", split_digits=False, split_punctuation=False
    )
    assert gpt2_tok.encode("\n\nhello") == [10, 10, 104, 101, 108, 108, 111]

    # Raw pointer FFI must not be exposed; safe decode_flat works for NumPy & PyTorch.
    assert not hasattr(gpt2_tok._raw, "decode_flat_ptr")
    ls = LuneString.from_list(["hello", " 123456", ""])
    arr, off = llama_tok.encode_batch_to_numpy(ls)
    assert llama_tok.decode_flat(arr, off).to_list() == ["hello", " 123456", ""]
    th, th_off = llama_tok.encode_batch_to_torch(ls)
    assert llama_tok.decode_flat(th, th_off).to_list() == ["hello", " 123456", ""]
