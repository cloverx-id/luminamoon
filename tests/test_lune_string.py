from __future__ import annotations

import warnings

import pytest

import luminamoon as lm
from luminamoon.data import (
    DataPipeline,
    FusedPipeline,
    LuneString,
    MinHashDeduplicator,
    QualityFilter,
    ResumablePipeline,
    StringTensor,
    create_resumable_collate,
)


def test_lune_string_top_level_and_core_ops() -> None:
    assert lm.LuneString is LuneString
    assert lm.StringTensor is StringTensor

    docs = ["short", "this string exceeds twelve inline bytes", "another sample text"]
    ls = LuneString.from_list(docs)
    assert len(ls) == 3
    assert ls.to_list() == docs
    assert ls[0] == "short"
    assert ls[-1] == "another sample text"
    assert ls[1:3].to_list() == docs[1:3]
    assert ls.inlined_count == 1
    assert ls.heap_count == 2
    assert repr(ls) == "LuneString(count=3, inlined=1, heap=2)"

    off_bytes, pay_bytes = ls.to_gpu_buffers()
    restored = LuneString.from_gpu_buffers(off_bytes, pay_bytes)
    assert restored == ls
    assert restored.hash_all() == ls.hash_all()


def test_lune_string_zero_copy_curation_stages() -> None:
    docs = [
        "Lumina Moon processes contiguous UTF-8 batches cleanly without GIL overhead.",
        "tiny",
        "Lumina Moon processes contiguous UTF-8 batches cleanly without GIL overhead.",
    ]
    ls = LuneString.from_list(docs)

    qf = QualityFilter(min_chars=10)
    cleaned = qf.filter_batch(ls)
    assert isinstance(cleaned, LuneString)
    assert len(cleaned) == 2

    mh = MinHashDeduplicator(threshold=0.85, num_perm=64)
    unique = mh.filter_batch(cleaned)
    assert isinstance(unique, LuneString)
    assert len(unique) == 1

    fused = FusedPipeline(trim_whitespace=True, min_chars=10)
    out = fused(ls)
    assert isinstance(out, LuneString)
    assert len(out) == 2


def test_string_tensor_deprecation_and_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMINAMOON_SUPPRESS_WARNINGS", raising=False)

    with pytest.warns(DeprecationWarning, match="LuneString"):
        st = StringTensor(["alpha", "beta"])

    assert type(st) is LuneString
    assert isinstance(st, LuneString)
    assert isinstance(st, StringTensor)
    assert issubclass(LuneString, StringTensor)
    assert issubclass(StringTensor, LuneString)

    ls = LuneString.from_list(["alpha", "beta"])
    assert isinstance(ls, StringTensor)
    assert ls == st

    with pytest.warns(DeprecationWarning, match="2.5.0"):
        st2 = StringTensor.from_list(["gamma"])
    assert st2.to_list() == ["gamma"]

    monkeypatch.setenv("LUMINAMOON_SUPPRESS_WARNINGS", "1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = StringTensor(["silent"])
        _ = StringTensor.from_list(["silent"])
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_pipeline_return_lune_string_and_deprecated_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMINAMOON_SUPPRESS_WARNINGS", raising=False)
    docs = ["first document", "second document", "third document"]

    dp = DataPipeline(docs, batch_size=2, return_lune_string=True)
    batches = list(dp)
    assert len(batches) == 2
    assert isinstance(batches[0], LuneString)
    assert batches[0].to_list() == ["first document", "second document"]

    rp = ResumablePipeline(docs, batch_size=2, return_lune_string=True)
    rp_batches = list(rp)
    assert isinstance(rp_batches[0], LuneString)

    collate = create_resumable_collate(return_lune_string=True)
    col_out = collate(docs[:2])
    assert isinstance(col_out, LuneString)

    with pytest.warns(DeprecationWarning, match="return_lune_string"):
        dp_old = DataPipeline(docs, batch_size=2, return_string_tensor=True)
    assert dp_old.return_lune_string is True
    assert dp_old.return_string_tensor is True

    with pytest.raises(ValueError, match="Conflicting values"):
        DataPipeline(docs, batch_size=2, return_lune_string=True, return_string_tensor=False)
