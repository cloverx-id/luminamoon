"""Tests for composable dual-stage RAM -> GPU `PreTensorPrefetcher`."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import torch

from luminamoon.data import LuneString, PreTensorPrefetcher, PrefetchStats


def test_prefetcher_string_tensor_auto_conversion_and_stats() -> None:
    batches = [
        LuneString.from_list(["hello", "world"]),
        LuneString.from_list(["luminamoon", "2026"]),
    ]
    with PreTensorPrefetcher(batches, device="cpu", prefetch_gpu=2, prefetch_ram=4) as loader:
        out = list(loader)
        st = loader.stats()

    assert len(out) == 2
    assert isinstance(st, PrefetchStats)
    assert st.batches_yielded == 2
    assert out[0]["offsets"].dtype == torch.int32
    assert out[0]["offsets"].tolist() == [0, 5, 10]
    assert out[0]["payload"].dtype == torch.uint8
    assert bytes(out[0]["payload"].tolist()) == b"helloworld"


def test_prefetcher_external_numpy_memmap_and_tokenizer_transform(tmp_path: Path) -> None:
    mm_path = tmp_path / "ext_tokens.dat"
    arr = np.memmap(mm_path, dtype=np.int32, mode="w+", shape=(6, 4))
    arr[:] = np.arange(24, dtype=np.int32).reshape(6, 4)
    arr.flush()

    def memmap_batches():
        for i in range(0, 6, 2):
            yield arr[i : i + 2]

    def fake_external_transform(x: np.ndarray) -> dict[str, np.ndarray]:
        return {"input_ids": x, "labels": x + 1}

    with PreTensorPrefetcher(
        memmap_batches(),
        device="cpu",
        prefetch_gpu=2,
        prefetch_ram=2,
        transform=fake_external_transform,
    ) as loader:
        got = list(loader)

    assert len(got) == 3
    assert torch.equal(got[0]["input_ids"], torch.arange(8, dtype=torch.int32).reshape(2, 4))
    assert torch.equal(got[0]["labels"], got[0]["input_ids"] + 1)
    del arr


def test_prefetcher_early_break_closes_without_deadlock_and_propagates_errors() -> None:
    def infinite_source():
        i = 0
        while True:
            yield torch.tensor([i], dtype=torch.int64)
            i += 1

    with PreTensorPrefetcher(infinite_source(), device="cpu", prefetch_gpu=2, prefetch_ram=2) as loader:
        seen = []
        for batch in loader:
            seen.append(int(batch.item()))
            if len(seen) == 3:
                break
    assert seen == [0, 1, 2]

    def failing_source():
        yield torch.tensor([10])
        yield torch.tensor([20])
        raise ValueError("corrupt external shard")

    seen_before_err: list[int] = []
    with pytest.raises(ValueError, match="corrupt external shard"):
        with PreTensorPrefetcher(failing_source(), device="cpu", prefetch_gpu=1, prefetch_ram=2) as loader:
            for item in loader:
                seen_before_err.append(int(item.item()))
                time.sleep(0.001)
    assert seen_before_err == [10, 20]


def test_prefetcher_empty_lune_string_and_readonly_or_negative_stride_numpy(tmp_path: Path) -> None:
    src = [
        LuneString.from_list([]),
        LuneString.from_list(["", ""]),
        np.arange(6, dtype=np.int32)[::-1],
    ]
    mm_path = tmp_path / "ro.bin"
    mm_w = np.memmap(mm_path, dtype=np.int32, mode="w+", shape=(4,))
    mm_w[:] = [1, 2, 3, 4]
    mm_w.flush()
    del mm_w
    mm_r = np.memmap(mm_path, dtype=np.int32, mode="r", shape=(4,))
    src.append(mm_r)

    with PreTensorPrefetcher(src, device="cpu", prefetch_gpu=1, prefetch_ram=2) as loader:
        got = list(loader)
    del mm_r

    assert got[0]["payload"].numel() == 0
    assert got[1]["payload"].numel() == 0
    assert got[2].tolist() == [5, 4, 3, 2, 1, 0]
    assert got[3].tolist() == [1, 2, 3, 4]
