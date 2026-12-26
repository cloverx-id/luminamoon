"""Tests for seekable multimodal `.lmst` / `.stringtensor` LMST containers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from luminamoon.data import (
    LMST_EXTENSION,
    LMST_MAGIC,
    LMSTReader,
    LMSTWriter,
    StringTensor,
    is_lmst_file,
)
from luminamoon.data._ffi import LMSTWriter as _RawLMSTWriter


def test_lmst_exports_and_magic_fallback(tmp_path: Path) -> None:
    assert LMST_MAGIC == b"LMST\x01\x00\x00\x00"
    assert LMST_EXTENSION == ".lmst"
    p = tmp_path / "not_lmst.lmst"
    p.write_bytes(b"NOT_LMST_HEADER")
    assert not is_lmst_file(p)


@pytest.mark.skipif(
    _RawLMSTWriter is None,
    reason="LMSTWriter requires rebuilt native Rust extension",
)
def test_lmst_roundtrip_and_renamed(tmp_path: Path) -> None:
    lmst_path = tmp_path / "shard.lmst"
    with LMSTWriter(lmst_path, modality="text", codec="lz4", metadata={"split": "train"}) as w:
        w.write_text_block(StringTensor.from_list(["row 0", "row 1"]))
        w.write_text_block(["row 2", "row 3"])

    renamed = tmp_path / "shard.renamed_blob"
    lmst_path.rename(renamed)
    assert is_lmst_file(renamed)

    r = LMSTReader.open(renamed)
    assert len(r) == 4
    assert r.num_blocks == 2
    assert r.metadata == {"split": "train"}
    assert r.read_text_slice(1, 2).to_list() == ["row 1", "row 2"]


@pytest.mark.skipif(
    _RawLMSTWriter is None,
    reason="LMSTWriter requires rebuilt native Rust extension",
)
def test_lmst_token_blocks_uint16_default_stream_and_uint32_fallback(tmp_path: Path) -> None:
    tok_path = tmp_path / "tokens.lmst"
    arr_u16 = np.array([0, 1, 512, 65535], dtype=np.uint16)
    stream_arr = np.arange(10, 26, dtype=np.uint16)

    with LMSTWriter(tok_path, modality="tokens", codec="lz4") as w:
        # Default dtype is uint16; offsets optional for contiguous 1D blocks
        w.write_token_block(arr_u16, np.array([0, 2, 4], dtype=np.uint32))
        n_stream_blocks = w.write_token_stream(stream_arr, block_tokens=6)
        assert n_stream_blocks == 3
        # Explicit uint32 for vocab > 65,536
        w.write_token_block([70000, 128000], dtype="uint32")
        # Bounds validation prevents silent uint16 wraparound
        with pytest.raises(ValueError, match="uint16"):
            w.write_token_block([65536])

    r = LMSTReader.open(tok_path)
    assert r.num_blocks == 5

    ids0, off0 = r.read_token_block_numpy(0)
    assert ids0.dtype == np.uint16
    assert ids0.tolist() == [0, 1, 512, 65535]
    assert off0.tolist() == [0, 2, 4]

    reconstructed = np.concatenate([r.read_token_block_numpy(i)[0] for i in range(1, 4)])
    assert reconstructed.dtype == np.uint16
    assert reconstructed.tolist() == stream_arr.tolist()

    ids4, off4 = r.read_token_block_numpy(4)
    assert ids4.dtype == np.uint32
    assert ids4.tolist() == [70000, 128000]
    assert off4.tolist() == [0, 2]

    torch = pytest.importorskip("torch")
    t_ids0, t_off0 = r.read_token_block_torch(0)
    assert t_ids0.dtype == torch.uint16
    assert t_ids0.tolist() == [0, 1, 512, 65535]
    assert t_off0.tolist() == [0, 2, 4]

    t_ids0_long, _ = r.read_token_block_torch(0, dtype=torch.long)
    assert t_ids0_long.dtype == torch.long
    assert t_ids0_long.tolist() == [0, 1, 512, 65535]
