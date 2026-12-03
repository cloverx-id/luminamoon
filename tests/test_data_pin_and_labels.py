from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    sys.path.insert(0, str(ROOT_PYTHON))

import luminamoon
from luminamoon.data import (
    DataPipeline,
    HashPinFilter,
    SequencePacker,
    verify_causal_label_alignment,
)

torch = pytest.importorskip("torch")
F = torch.nn.functional


class _SimpleTok:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [10 + (ord(ch) % 97) for ch in text]


@pytest.mark.parametrize("mode", ["best_fit", "concat", "pad"])
def test_shift_labels_false_and_as_hf_inputs_match_shifted_loss(mode: str) -> None:
    docs = [
        [11, 12, 13, 14, 2],
        [21, 22, 23, 2],
        [31, 32, 33, 34, 35, 2],
        [41, 42, 2],
    ]
    packer_shifted = SequencePacker(
        batch_size=2, seq_len=12, mode=mode, pad_token_id=0, ignore_index=-100, shift_labels=True
    )
    packer_unshifted = SequencePacker(
        batch_size=2, seq_len=12, mode=mode, pad_token_id=0, ignore_index=-100, shift_labels=False
    )
    for idx, toks in enumerate(docs):
        lm = [i != 1 for i in range(len(toks))]
        packer_shifted.add_document(toks, "s", idx, loss_mask=lm)
        packer_unshifted.add_document(toks, "s", idx, loss_mask=lm)

    b_shifted = packer_shifted.flush()[0]
    b_unshifted = packer_unshifted.flush()[0]

    assert b_shifted.labels_shifted is True
    assert b_unshifted.labels_shifted is False
    assert torch.equal(b_shifted.input_ids, b_unshifted.input_ids)
    assert torch.equal(b_shifted.doc_ids, b_unshifted.doc_ids)

    # Shifted labels[:, :-1] must equal unshifted labels[:, 1:] across document boundaries.
    assert torch.equal(b_shifted.labels[:, :-1], b_unshifted.labels[:, 1:])

    hf_from_shifted = b_shifted.as_hf_inputs()
    hf_from_unshifted = b_unshifted.as_hf_inputs()
    assert torch.equal(hf_from_shifted["labels"][:, 1:], b_shifted.labels[:, :-1])
    assert torch.equal(hf_from_unshifted["labels"], b_unshifted.labels)

    # Cross-entropy parity between direct pre-shifted loss and HF internal-shift loss.
    torch.manual_seed(7)
    logits = torch.randn(b_shifted.input_ids.shape[0], b_shifted.input_ids.shape[1], 64)
    loss_direct = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 64),
        b_shifted.labels[:, :-1].reshape(-1),
        ignore_index=-100,
    )
    loss_hf_unshifted = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 64),
        b_unshifted.labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_hf_converted = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 64),
        hf_from_shifted["labels"][:, 1:].reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(loss_direct, loss_hf_unshifted, atol=0.0, rtol=0.0)
    assert torch.allclose(loss_direct, loss_hf_converted, atol=0.0, rtol=0.0)


def test_continue_mode_preserves_all_chunk_boundary_targets_under_shift_labels_false() -> None:
    toks = list(range(10, 42))
    expected_targets = toks[1:]

    p_sh = SequencePacker(
        batch_size=1, seq_len=12, mode="continue", overlap=3, cont_token_id=9, shift_labels=True
    )
    p_un = SequencePacker(
        batch_size=1, seq_len=12, mode="continue", overlap=3, cont_token_id=9, shift_labels=False
    )
    assert p_sh.carry_boundary_label is True
    assert p_un.carry_boundary_label is False

    p_sh.add_document(toks, "s", 0)
    p_un.add_document(toks, "s", 0)
    sh_batches = p_sh.flush()
    un_batches = p_un.flush()
    assert len(sh_batches) == len(un_batches) >= 2

    sh_supervised = [
        int(v) for b in sh_batches for v in b.labels.reshape(-1).tolist() if int(v) != -100
    ]
    un_supervised = [
        int(v) for b in un_batches for v in b.labels[:, 1:].reshape(-1).tolist() if int(v) != -100
    ]
    assert sh_supervised == expected_targets
    assert un_supervised == expected_targets

    with pytest.raises(ValueError, match="carry_boundary_label=True requires shift_labels=True"):
        SequencePacker(batch_size=1, seq_len=12, mode="continue", shift_labels=False, carry_boundary_label=True)

    for bs, bu in zip(sh_batches, un_batches):
        assert verify_causal_label_alignment(bs.input_ids, bs.labels) == "shifted"
        assert verify_causal_label_alignment(bu.input_ids, bu.labels) == "unshifted"
        assert verify_causal_label_alignment(bs.input_ids, bs.as_hf_inputs()["labels"]) == "unshifted"

        # Simulate an accidental double-shift: slicing labels[:, 1:] on already-shifted labels.
        assert verify_causal_label_alignment(bs.input_ids[:, :-1], bs.labels[:, 1:]) == "double_shifted"


def test_verify_causal_label_alignment_edge_cases() -> None:
    inp_np = np.array([[5, 6, 7, 8, 9]], dtype=np.int64)
    assert verify_causal_label_alignment(inp_np, np.full_like(inp_np, -100)) == "empty"
    assert verify_causal_label_alignment(inp_np, np.array([[99, 98, 97, 96, 95]], dtype=np.int64)) == "unknown"

    # Repeating tokens tie across offsets and must report 'ambiguous' instead of silently biasing.
    const_inp = np.full((1, 8), 5, dtype=np.int64)
    assert verify_causal_label_alignment(const_inp, np.array([[5, 5, 5, 5, 5, 5, 5, -100]])) == "ambiguous"
    assert verify_causal_label_alignment(const_inp, np.array([[5, 5, 5, 5, 5, 5, -100, -100]])) == "ambiguous"

    # 3D (B, G, T) inputs reshape cleanly along the last sequence axis; 0D scalars raise ValueError.
    inp_3d = np.array([[[1, 2, 3, 4], [5, 6, 7, 8]]], dtype=np.int64)
    lbl_3d = np.array([[[2, 3, 4, -100], [6, 7, 8, -100]]], dtype=np.int64)
    assert verify_causal_label_alignment(inp_3d, lbl_3d) == "shifted"
    with pytest.raises(ValueError, match="0D scalar"):
        verify_causal_label_alignment(np.array(5), np.array(5))


def test_datapipeline_shift_labels_option() -> None:
    tok = _SimpleTok()
    texts = [f"Document number {i} with distinct payload {i * 17}" for i in range(12)]
    b_sh = next(iter(DataPipeline(texts, tokenizer=tok, batch_size=2, seq_len=32, packing="concat", shift_labels=True)))
    b_un = next(iter(DataPipeline(texts, tokenizer=tok, batch_size=2, seq_len=32, packing="concat", shift_labels=False)))

    assert b_sh.labels_shifted is True
    assert b_un.labels_shifted is False
    assert torch.equal(b_sh.input_ids, b_un.input_ids)
    assert torch.equal(b_sh.labels[:, :-1], b_un.labels[:, 1:])
    assert verify_causal_label_alignment(b_sh.input_ids, b_sh.labels) == "shifted"
    assert verify_causal_label_alignment(b_un.input_ids, b_un.labels) == "unshifted"


def test_hash_pin_filter_record_save_replay_disjoint_and_drift(tmp_path: Path) -> None:
    tok = _SimpleTok()
    corpus = [
        f"Unique bilingual article {i}: mathematics, physics, and Nusantara history item {i * 31}."
        for i in range(40)
    ]
    # Add duplicate entries to verify deduplication inside HashPinFilter.
    noisy_stream = corpus[:10] + corpus[:5] + corpus[10:]

    val_pin_path = tmp_path / "val_pins.bin"
    train_pin_path = tmp_path / "train_pins.bin"

    # Run 1: Record hash-disjoint validation (8 docs) and training (remaining 32 docs) pins.
    val_rec = HashPinFilter(mode="record", max_docs=8)
    val_batches_r1 = list(
        DataPipeline(
            noisy_stream,
            tokenizer=tok,
            batch_size=2,
            seq_len=32,
            packing="concat",
            clean=False,
            dedup=None,
            filter_fn=val_rec,
        )
    )
    assert val_rec.matched_count == 8
    assert val_rec.is_complete is True
    val_rec.save(val_pin_path)
    assert val_pin_path.stat().st_size == 16 + 8 * 16

    train_rec = HashPinFilter(mode="record", exclude_path=val_pin_path)
    train_batches_r1 = list(
        DataPipeline(
            noisy_stream,
            tokenizer=tok,
            batch_size=2,
            seq_len=32,
            packing="concat",
            clean=False,
            dedup=None,
            filter_fn=train_rec,
        )
    )
    assert train_rec.matched_count == 32
    assert set(val_rec.hashes).isdisjoint(set(train_rec.hashes))
    train_rec.save(train_pin_path)

    # Run 2: Replay against a stream containing extra unpinned docs and duplicates; must produce identical batches.
    augmented_stream = ["Extra unseen document A"] + noisy_stream + ["Extra unseen document B"]
    val_rep = HashPinFilter.load(val_pin_path)
    val_batches_r2 = list(
        DataPipeline(
            augmented_stream,
            tokenizer=tok,
            batch_size=2,
            seq_len=32,
            packing="concat",
            clean=False,
            dedup=None,
            prefetch_batches=2,
            filter_fn=val_rep,
        )
    )
    assert val_rep.is_complete is True
    assert val_rep.missing_count == 0
    assert len(val_batches_r1) == len(val_batches_r2)
    for b1, b2 in zip(val_batches_r1, val_batches_r2):
        assert torch.equal(b1.input_ids, b2.input_ids)
        assert torch.equal(b1.labels, b2.labels)

    train_rep = HashPinFilter.load(train_pin_path, exclude_path=val_pin_path)
    train_batches_r2 = list(
        DataPipeline(
            augmented_stream,
            tokenizer=tok,
            batch_size=2,
            seq_len=32,
            packing="concat",
            clean=False,
            dedup=None,
            prefetch_batches=2,
            filter_fn=train_rep,
        )
    )
    assert train_rep.is_complete is True
    assert len(train_batches_r1) == len(train_batches_r2)
    for b1, b2 in zip(train_batches_r1, train_batches_r2):
        assert torch.equal(b1.input_ids, b2.input_ids)
        assert torch.equal(b1.labels, b2.labels)

    # Drift detection: missing upstream documents leave missing_count > 0.
    val_rep.reset_replay()
    for doc in corpus[:5]:
        val_rep(doc)
    assert val_rep.matched_count == 5
    assert val_rep.missing_count == 3
    assert val_rep.is_complete is False

    # Corrupted, truncated, and mismatched-algorithm manifests are rejected cleanly.
    bad_file = tmp_path / "bad_pins.bin"
    bad_file.write_bytes(b"NOPE" + struct.pack("<HHQ", 1, 1, 0))
    with pytest.raises(ValueError, match="expected magic"):
        HashPinFilter.load(bad_file)
    active_algo = 1 if val_rec.hash_algorithm == "xxh3_128" else 2
    wrong_algo = 2 if active_algo == 1 else 1
    trunc_file = tmp_path / "trunc_pins.bin"
    trunc_file.write_bytes(struct.pack("<4sHHQ", b"LMPN", 1, active_algo, 2) + b"\x00" * 16)
    with pytest.raises(ValueError, match="Corrupted hash-pin file"):
        HashPinFilter.load(trunc_file)
    trunc_wrong_algo = tmp_path / "trunc_wrong_algo_pins.bin"
    trunc_wrong_algo.write_bytes(struct.pack("<4sHHQ", b"LMPN", 1, wrong_algo, 2) + b"\x00" * 16)
    with pytest.raises(ValueError, match="Corrupted hash-pin file"):
        HashPinFilter.load(trunc_wrong_algo)
    mismatch_file = tmp_path / "mismatch_algo.bin"
    mismatch_file.write_bytes(struct.pack("<4sHHQ", b"LMPN", 1, wrong_algo, 0))
    with pytest.raises(ValueError, match="Hash algorithm mismatch"):
        HashPinFilter.load(mismatch_file)


def test_hash_pin_filter_prefetch_resume_dedup_isolation_and_concurrent_save(tmp_path: Path) -> None:
    tok = _SimpleTok()
    corpus = [f"Long document {i} " + ("mathematics physics history " * 4) + f"end-{i}" for i in range(30)]
    pin_path = tmp_path / "all_pins.bin"
    rec = HashPinFilter(mode="record")
    for doc in corpus:
        assert rec(doc) is True
    rec.save(pin_path)

    # 1. Early stop + checkpoint/resume with prefetch_batches > 0 must not lose prefetched docs.
    ckpt_base = tmp_path / "ckpt_prefetch"
    rep = HashPinFilter.load(pin_path)
    pipe1 = DataPipeline(
        corpus,
        tokenizer=tok,
        batch_size=1,
        seq_len=32,
        packing="concat",
        clean=False,
        dedup=None,
        prefetch_batches=4,
        checkpoint=ckpt_base,
        filter_fn=rep,
    )
    seen_refs: list[tuple[str, int]] = []
    it1 = iter(pipe1)
    first_batch = next(it1)
    seen_refs.extend(first_batch.source_refs)
    pipe1.commit()
    pipe1.close()

    pipe2 = DataPipeline(
        corpus,
        tokenizer=tok,
        batch_size=1,
        seq_len=32,
        packing="concat",
        clean=False,
        dedup=None,
        prefetch_batches=4,
        checkpoint=ckpt_base,
        filter_fn=rep,
    )
    for b in pipe2:
        seen_refs.extend(b.source_refs)
    pipe2.close()
    assert len(set(seen_refs)) == len(corpus)
    assert rep.is_complete is True
    assert rep.missing_count == 0

    # 2. Rejected docs in filter_fn must not pollute exact deduplicator or MinHash state.
    val_pins = HashPinFilter(mode="record")
    for doc in corpus[:4]:
        val_pins(doc)
    train_pipe = DataPipeline(
        corpus[:8],
        tokenizer=None,
        batch_size=2,
        clean=False,
        dedup="exact",
        prefetch_batches=0,
        filter_fn=HashPinFilter(mode="record", exclude_hashes=val_pins),
    )
    emitted_docs = [d for batch in train_pipe for d in batch]
    assert len(emitted_docs) == 4
    assert train_pipe.deduplicator is not None
    assert not any(train_pipe.deduplicator.is_seen(d) for d in corpus[:4])

    # 3. Concurrent multi-thread save() to the same path must not collide on temp files.
    concurrent_path = tmp_path / "concurrent_pins.bin"
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(rec.save, concurrent_path) for _ in range(24)]
        for f in futs:
            f.result()
    reloaded = HashPinFilter.load(concurrent_path)
    assert reloaded.hashes == rec.hashes

    # 4. Input validation: reject out-of-range u128, bools, and respect max_docs on pinned_hashes.
    with pytest.raises(ValueError, match="out of unsigned 128-bit range"):
        HashPinFilter(mode="record", pinned_hashes=[-1])
    with pytest.raises(TypeError, match="must be int"):
        HashPinFilter(mode="record", pinned_hashes=[True])  # type: ignore[list-item]
    capped = HashPinFilter(mode="record", max_docs=2, pinned_hashes=[1, 2, 3, 4])
    assert capped.hashes == (1, 2)
    assert (True in capped) is False

    # 5. Deferred max_docs with deduplicate=False counts duplicate pending docs accurately.
    dup_docs = ["duplicate payload"] * 6
    dup_rec = HashPinFilter(mode="record", max_docs=3, deduplicate=False)
    emitted_dup = [
        d
        for batch in DataPipeline(
            dup_docs, tokenizer=None, batch_size=1, clean=False, dedup=None, prefetch_batches=2, filter_fn=dup_rec
        )
        for d in batch
    ]
    assert len(emitted_dup) == 3
    assert dup_rec.matched_count == 3

    # 6. Top-level lazy exports stay in sync with luminamoon.data.
    assert luminamoon.HashPinFilter is HashPinFilter
    assert luminamoon.verify_causal_label_alignment is verify_causal_label_alignment

    # 7. tokenizer=None + prefetch_batches=0 + drop_last=True must not commit dropped tail docs.
    tail_docs = [f"Doc {i} unique payload {i * 19}" for i in range(6)]
    rec_drop = HashPinFilter(mode="record")
    yielded_drop = [
        d
        for batch in DataPipeline(
            tail_docs,
            tokenizer=None,
            batch_size=4,
            clean=False,
            dedup=None,
            drop_last=True,
            prefetch_batches=0,
            filter_fn=rec_drop,
        )
        for d in batch
    ]
    assert len(yielded_drop) == 4
    assert rec_drop.matched_count == 4
    drop_pin_path = tmp_path / "drop_last_pins.bin"
    rec_drop.save(drop_pin_path)

    # Replay mode with tokenizer=None, prefetch_batches=0, drop_last=True also commits only yielded docs.
    rep_drop = HashPinFilter.load(drop_pin_path)
    yielded_rep = [
        d
        for batch in DataPipeline(
            tail_docs,
            tokenizer=None,
            batch_size=3,
            clean=False,
            dedup=None,
            drop_last=True,
            prefetch_batches=0,
            filter_fn=rep_drop,
        )
        for d in batch
    ]
    assert len(yielded_rep) == 3
    assert rep_drop.matched_count == 3
    assert rep_drop.missing_count == 1

    # 8. mode="replay" rejects max_docs explicitly instead of silently ignoring it.
    with pytest.raises(ValueError, match="max_docs is only supported when mode='record'"):
        HashPinFilter(mode="replay", pinned_hashes=[101, 202], max_docs=1)

    # 9. Consistent default clean=True curation keeps val/train hash-disjoint on whitespace/CRLF inputs.
    dirty_docs = [
        "  Validation sample with whitespace and CRLF.\r\n",
        "  Training sample with whitespace and CRLF.\r\n",
    ]
    val_clean_pins = HashPinFilter(mode="record", max_docs=1)
    for _ in DataPipeline(dirty_docs, tokenizer=None, batch_size=1, dedup=None, filter_fn=val_clean_pins):
        if val_clean_pins.is_complete:
            break
    val_clean_path = tmp_path / "val_clean_pins.bin"
    val_clean_pins.save(val_clean_path)

    train_clean_pins = HashPinFilter(mode="record", exclude_path=val_clean_path)
    train_clean_batches = list(
        DataPipeline(dirty_docs, tokenizer=tok, batch_size=1, seq_len=32, packing="pad", filter_fn=train_clean_pins)
    )
    assert len(train_clean_batches) == 1
    assert train_clean_pins.matched_count == 1
    val_clean_rep = HashPinFilter.load(val_clean_path)
    _ = list(DataPipeline(dirty_docs, tokenizer=tok, batch_size=1, seq_len=32, packing="pad", filter_fn=val_clean_rep))
    assert val_clean_rep.matched_count == 1
    assert val_clean_rep.missing_count == 0
