from __future__ import annotations

import random

from luminamoon.data import MinHashDeduplicator, QualityFilter, StringTensor


def test_public_minhash_and_quality_filter_string_tensor_roundtrip() -> None:
    rng = random.Random(123)
    vocab = [f"tok{v:04d}" for v in range(2000)]
    unique_docs = [" ".join(rng.choices(vocab, k=60)) for _ in range(180)]
    identical_dups = unique_docs[:25]
    near_dups = [d[:-4] + "zzzz" for d in unique_docs[25:50]]
    batch = unique_docs + identical_dups + near_dups
    st = StringTensor.from_list(batch)

    mh_list = MinHashDeduplicator(threshold=0.85, k_shingle=5, num_perm=128)
    mh_st = MinHashDeduplicator(threshold=0.85, k_shingle=5, num_perm=128)

    out_list = mh_list.filter_batch(batch)
    out_st = mh_st.filter_batch(st)

    assert isinstance(out_st, StringTensor)
    assert len(out_list) == 180
    assert out_st.to_list() == out_list

    # Empty StringTensor preserves StringTensor return type
    empty_st = StringTensor.from_list([])
    empty_mh = mh_st.filter_batch(empty_st)
    assert isinstance(empty_mh, StringTensor)
    assert len(empty_mh) == 0

    # QualityFilter StringTensor filter_batch and filter_flags parity
    qf = QualityFilter(
        min_chars=20,
        min_words=5,
        min_entropy=2.0,
        max_repetition_ratio=0.5,
        max_symbol_ratio=0.3,
    )
    mixed = unique_docs[:40] + ["short", "spam spam spam spam spam spam spam spam", "@@@###$$$%%%^^^&&&***"]
    mixed_st = StringTensor.from_list(mixed)

    qf_list = qf.filter_batch(mixed)
    qf_st = qf.filter_batch(mixed_st)
    assert isinstance(qf_st, StringTensor)
    assert qf_st.to_list() == qf_list
    assert qf.filter_flags(mixed_st) == qf.filter_flags(mixed)

    empty_qf = qf.filter_batch(empty_st)
    assert isinstance(empty_qf, StringTensor)
    assert len(empty_qf) == 0
    assert qf.filter_flags(empty_st) == []
