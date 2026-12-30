"""Tests for seekable multimodal `.lune` Lune containers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from luminamoon.data import (
    LUNE_EXTENSION,
    LUNE_MAGIC,
    LuneReader,
    LuneWriter,
    LuneString,
    is_lune_file,
)
from luminamoon.data._ffi import LuneWriter as _RawLuneWriter


def test_lune_exports_and_magic_fallback(tmp_path: Path) -> None:
    assert LUNE_MAGIC == b"LUNE\x01\x00\x00\x00"
    assert LUNE_EXTENSION == ".lune"
    p = tmp_path / "not_lune.lune"
    p.write_bytes(b"NOT_Lune_HEADER")
    assert not is_lune_file(p)


@pytest.mark.skipif(
    _RawLuneWriter is None,
    reason="LuneWriter requires rebuilt native Rust extension",
)
def test_lune_roundtrip_and_renamed(tmp_path: Path) -> None:
    lune_path = tmp_path / "shard.lune"
    with LuneWriter(lune_path, modality="text", codec="lz4", metadata={"split": "train"}) as w:
        w.write_text_block(LuneString.from_list(["row 0", "row 1"]))
        w.write_text_block(["row 2", "row 3"])

    renamed = tmp_path / "shard.renamed_blob"
    lune_path.rename(renamed)
    assert is_lune_file(renamed)

    r = LuneReader.open(renamed)
    assert len(r) == 4
    assert r.num_blocks == 2
    assert r.metadata == {"split": "train"}
    assert r.read_text_slice(1, 2).to_list() == ["row 1", "row 2"]


@pytest.mark.skipif(
    _RawLuneWriter is None,
    reason="LuneWriter requires rebuilt native Rust extension",
)
def test_lune_token_blocks_uint16_default_stream_and_uint32_fallback(tmp_path: Path) -> None:
    tok_path = tmp_path / "tokens.lune"
    arr_u16 = np.array([0, 1, 512, 65535], dtype=np.uint16)
    stream_arr = np.arange(10, 26, dtype=np.uint16)

    with LuneWriter(tok_path, modality="tokens", codec="lz4") as w:
        # Default dtype is uint16; offsets optional for contiguous 1D blocks
        w.write_token_block(arr_u16, np.array([0, 2, 4], dtype=np.uint32))
        n_stream_blocks = w.write_token_stream(stream_arr, block_tokens=6)
        assert n_stream_blocks == 3
        # Explicit uint32 for vocab > 65,536
        w.write_token_block([70000, 128000], dtype="uint32")
        # Bounds validation prevents silent uint16 wraparound
        with pytest.raises(ValueError, match="uint16"):
            w.write_token_block([65536])

    r = LuneReader.open(tok_path)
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


def test_lune_raw_rgb_image_block_roundtrip(tmp_path: Path) -> None:
    if _RawLuneWriter is None:
        pytest.skip("Native Rust extension not loaded")

    rgb_path = tmp_path / "vision.lune"
    img0 = bytes([1, 2, 3, 4, 5, 6])  # 2x1 RGB
    img1 = bytes([200] * (3 * 2 * 3))  # 3x2 RGB

    with LuneWriter(rgb_path, modality="raw_rgb", codec="none") as w:
        w.write_raw_rgb_block([2, 3], [1, 2], [5, 9], [img0, img1])
        with pytest.raises(ValueError):
            w.write_raw_rgb_block([2], [2], [0], [img0])

    assert is_lune_file(rgb_path)
    r = LuneReader.open(rgb_path)
    assert r.modality == "raw_rgb"
    assert r.num_blocks == 1
    assert r.total_rows == 2

    blk = r.read_raw_rgb_block(0)
    assert blk["widths"] == [2, 3]
    assert blk["heights"] == [1, 2]
    assert blk["labels"] == [5, 9]
    assert blk["offsets"] == [0, 6]
    assert blk["payload"][:6] == img0
    assert blk["payload"][6:24] == img1
