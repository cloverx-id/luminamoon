from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from luminamoon.data import (
    DistributedShardPlanner,
    FastBPETokenizer,
    LuneImage,
    LuneString,
    LuneWriter,
    PreTensorPrefetcher,
    ShardDescriptor,
    StringTensor,
    TokenRingBuffer,
    UnigramTokenizer,
)


def test_prefetcher_close_unblocks_waiting_consumer() -> None:
    gate = threading.Event()

    def slow_source():
        yield {"x": np.zeros((2,), dtype=np.float32)}
        gate.wait(timeout=5.0)
        yield {"x": np.ones((2,), dtype=np.float32)}

    pf = PreTensorPrefetcher(slow_source(), device="cpu", prefetch_ram=1, prefetch_gpu=1)
    it = iter(pf)
    first = next(it)
    assert "x" in first

    done = threading.Event()

    def consumer():
        try:
            next(it)
        except StopIteration:
            pass
        finally:
            done.set()

    t = threading.Thread(target=consumer, daemon=True)
    t.start()
    time.sleep(0.05)
    pf.close()
    assert done.wait(timeout=1.5), "Consumer hung after PreTensorPrefetcher.close()"
    gate.set()


def test_tokenizer_json_roundtrip_preserves_control_ids_and_flags() -> None:
    bpe_vocab = [(bytes([b]), b) for b in range(256)] + [
        (b"<unk>", 256),
        (b"<s>", 257),
        (b"</s>", 258),
    ]
    bpe = FastBPETokenizer.from_parts(
        bpe_vocab,
        [],
        special_tokens=[("<unk>", 256), ("<s>", 257), ("</s>", 258)],
        unk_id=256,
        bos_id=257,
        eos_id=258,
    )
    bpe_reloaded = FastBPETokenizer.from_json(bpe.to_json())
    assert bpe_reloaded.encode("hi") == bpe.encode("hi")
    assert bpe_reloaded.encode("hi")[0] == 257 and bpe_reloaded.encode("hi")[-1] == 258

    uni = UnigramTokenizer.train(
        ["Hello   World", "Hello again", "World hello"],
        vocab_size=300,
        lowercase=True,
        remove_extra_whitespaces=True,
    )
    uni_reloaded = UnigramTokenizer.from_json(uni.to_json())
    assert uni_reloaded.encode("  HELLO   WORLD  ") == uni.encode("  HELLO   WORLD  ")

    import json as _json
    raw_obj = _json.loads(uni.to_json())
    raw_obj["model"]["vocab"][0][1] = float("nan")
    with pytest.raises(ValueError):
        UnigramTokenizer.from_json(_json.dumps(raw_obj, allow_nan=True))


def test_lune_writer_abort_string_tensor_subclass_planner_image_and_ring(tmp_path: Path) -> None:
    target = tmp_path / "aborted.lune"
    with pytest.raises(RuntimeError, match="boom"):
        with LuneWriter(target, modality="text") as w:
            w.write_text_block(LuneString.from_list(["hello"]))
            raise RuntimeError("boom")
    assert not target.exists()
    assert not list(tmp_path.glob("aborted.lune.tmp*"))

    # User subclass of deprecated StringTensor must not match plain LuneString instances.
    class _UserStrSub(StringTensor):
        pass

    ls = LuneString.from_list(["a"])
    assert not isinstance(ls, _UserStrSub)
    assert not issubclass(LuneString, _UserStrSub)

    # DistributedShardPlanner rejects mismatched topology on load_state_dict.
    shards = [ShardDescriptor(uri="s0.lune", num_blocks=8, total_rows=64)]
    p1 = DistributedShardPlanner(shards, rank=1, world_size=4)
    st = p1.state_dict()
    p0 = DistributedShardPlanner(shards, rank=0, world_size=2)
    with pytest.raises(ValueError, match="topology mismatch"):
        p0.load_state_dict(st)

    # LuneImage empty to_numpy & overlap guard.
    empty_img = LuneImage.from_numpy(np.empty((0, 4, 4, 3), dtype=np.uint8))
    assert empty_img.to_numpy().shape == (0, 0, 0, 3) or empty_img.to_numpy().shape[0] == 0
    img = LuneImage.from_numpy(np.zeros((1, 4, 4, 3), dtype=np.uint8))
    if hasattr(img._raw, "data_ptr") and hasattr(img._raw, "copy_into_ptr"):
        with pytest.raises(ValueError, match="overlap"):
            img._raw.copy_into_ptr(img._raw.data_ptr, img.nbytes)

    # TokenRingBuffer int32 bounds check rejects silent truncation.
    rb = TokenRingBuffer(capacity_tokens=64, batch_size=1, seq_len=4, token_dtype="int32")
    with pytest.raises(ValueError, match="int32 range"):
        rb.push(np.array([1 << 35], dtype=np.int64))
