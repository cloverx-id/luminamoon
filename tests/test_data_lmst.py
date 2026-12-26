"""Tests for seekable multimodal `.st` / `.stringtensor` LMST containers."""

from __future__ import annotations

from pathlib import Path

import pytest

from luminamoon.data import LMST_MAGIC, LMSTReader, LMSTWriter, StringTensor, is_lmst_file
from luminamoon.data._ffi import LMSTWriter as _RawLMSTWriter


def test_lmst_exports_and_magic_fallback(tmp_path: Path) -> None:
    assert LMST_MAGIC == b"LMST\x01\x00\x00\x00"
    p = tmp_path / "not_lmst.st"
    p.write_bytes(b"NOT_LMST_HEADER")
    assert not is_lmst_file(p)


@pytest.mark.skipif(
    _RawLMSTWriter is None,
    reason="LMSTWriter requires rebuilt native Rust extension",
)
def test_lmst_roundtrip_st_stringtensor_and_renamed(tmp_path: Path) -> None:
    st_path = tmp_path / "shard.st"
    with LMSTWriter(st_path, modality="text", codec="lz4", metadata={"split": "train"}) as w:
        w.write_text_block(StringTensor.from_list(["row 0", "row 1"]))
        w.write_text_block(["row 2", "row 3"])

    renamed = tmp_path / "shard.renamed_blob"
    st_path.rename(renamed)
    assert is_lmst_file(renamed)

    r = LMSTReader.open(renamed)
    assert len(r) == 4
    assert r.num_blocks == 2
    assert r.metadata == {"split": "train"}
    assert r.read_text_slice(1, 2).to_list() == ["row 1", "row 2"]
