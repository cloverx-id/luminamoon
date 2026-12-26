"""Tests for composable dual-stage RAM -> GPU `PreTensorPrefetcher`."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import torch

from luminamoon.data import PreTensorPrefetcher, PrefetchStats, StringTensor


def test_prefetcher_string_tensor_auto_conversion_and_stats() -> None:
    batches = [
        StringTensor.from_list(["hello", "world"]),
        StringTensor.from_list(["luminamoon", "2026"]),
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
        yield torch.tensor([1])
        raise ValueError("corrupt external shard")

    with pytest.raises(ValueError, match="corrupt external shard"):
        with PreTensorPrefetcher(failing_source(), device="cpu", prefetch_gpu=1, prefetch_ram=2) as loader:
            for _ in loader:
                time.sleep(0.001)
