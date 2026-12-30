"""Tests for TokenRingBuffer uint16 storage, EOD label masking, doc_ids, and local memmap streaming."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from luminamoon.data import TokenRingBuffer, verify_causal_label_alignment


def test_ring_buffer_uint16_storage_and_bounds_validation() -> None:
    rb = TokenRingBuffer(
        capacity_tokens=64,
        auto_prefill_tokens=0,
        batch_size=1,
        seq_len=4,
        token_dtype="uint16",
        pin_memory=False,
    )
    assert rb.token_dtype == "uint16"
    assert rb._ring.dtype == np.uint16

    rb.push(np.array([0, 1, 32768, 65534, 65535], dtype=np.uint16))
    rb.mark_eof()
    x, y = rb.next_batch()
    assert x.tolist() == [[0, 1, 32768, 65534]]
    assert y.tolist() == [[1, 32768, 65534, 65535]]

    with pytest.raises(ValueError, match="uint16"):
        rb.push([65536])
    with pytest.raises(ValueError, match="uint16"):
        rb.push([-1])
    with pytest.raises(ValueError, match="eos_token_id"):
        TokenRingBuffer(token_dtype="uint16", eos_token_id=65536, auto_prefill_tokens=0)
    rb.close()


def test_ring_buffer_eod_label_masking_and_doc_ids_alignment() -> None:
    eod = 65534
    with pytest.raises(ValueError, match="eos_token_id"):
        TokenRingBuffer(mask_eod_labels=True, auto_prefill_tokens=0)
    with pytest.raises(ValueError, match="eos_token_id"):
        TokenRingBuffer(return_doc_ids=True, auto_prefill_tokens=0)

    # Docs: [10, 11, eod], [20, 21, eod], [30, 31, 32]
    stream = np.array([10, 11, eod, 20, 21, eod, 30, 31, 32], dtype=np.uint16)
    rb = TokenRingBuffer(
        capacity_tokens=32,
        auto_prefill_tokens=0,
        batch_size=1,
        seq_len=8,
        eos_token_id=eod,
        token_dtype="uint16",
        mask_eod_labels=True,
        return_doc_ids=True,
        ignore_index=-100,
        pin_memory=False,
    )
    rb.push(stream)
    rb.mark_eof()

    batch = rb.next_batch()
    assert len(batch) == 3
    x, y, doc_ids = batch
    assert x.tolist() == [[10, 11, eod, 20, 21, eod, 30, 31]]
    # Predicting eod from doc end is kept; predicting next doc's 1st token from eod is masked (-100)
    assert y.tolist() == [[11, eod, -100, 21, eod, -100, 31, 32]]
    assert doc_ids.tolist() == [[1, 1, 1, 2, 2, 2, 3, 3]]

    assert verify_causal_label_alignment(x, y, ignore_index=-100) == "shifted"
    boundaries = doc_ids[0, :-1] != doc_ids[0, 1:]
    assert int(boundaries.sum().item()) == 2
    assert bool((y[0, :-1][boundaries] == -100).all())
    rb.close()


def test_ring_buffer_eod_edge_cases_and_numpy_fallback() -> None:
    eod = 99
    # Leading EOD, consecutive EODs, and trailing EOD at t = T - 1
    rb = TokenRingBuffer(
        capacity_tokens=32,
        auto_prefill_tokens=0,
        batch_size=1,
        seq_len=5,
        eos_token_id=eod,
        token_dtype="uint16",
        mask_eod_labels=True,
        return_doc_ids=True,
        pin_memory=False,
    )
    rb._torch = None  # Force pure-NumPy path
    rb.push(np.array([eod, 5, eod, eod, eod, 7], dtype=np.uint16))
    rb.mark_eof()

    x, y, doc_ids = rb.next_batch()
    assert x.dtype == np.uint16
    assert y.dtype == np.int64
    assert doc_ids.dtype == np.int32
    assert x.tolist() == [[eod, 5, eod, eod, eod]]
    assert y.tolist() == [[-100, eod, -100, -100, -100]]
    assert doc_ids.tolist() == [[1, 2, 2, 3, 4]]
    rb.close()

    # seq_len = 1 edge case
    rb1 = TokenRingBuffer(
        capacity_tokens=16,
        auto_prefill_tokens=0,
        batch_size=1,
        seq_len=1,
        eos_token_id=eod,
        token_dtype="uint16",
        mask_eod_labels=True,
        return_doc_ids=True,
        pin_memory=False,
    )
    rb1.push(np.array([eod, 42], dtype=np.uint16))
    rb1.mark_eof()
    x1, y1, d1 = rb1.next_batch()
    assert x1.tolist() == [[eod]]
    assert y1.tolist() == [[-100]]
    assert d1.tolist() == [[1]]
    rb1.close()


def test_ring_buffer_local_uint16_memmap_streaming(tmp_path: Path) -> None:
    eod = 65534
    bin_path = tmp_path / "local_tokens.bin"
    docs = [
        np.array([100, 101, 102], dtype=np.uint16),
        np.array([200, 201, 202, 203], dtype=np.uint16),
        np.array([300, 301, 302, 303, 304], dtype=np.uint16),
    ]
    raw = np.concatenate([np.append(d, np.uint16(eod)) for d in docs])
    raw.tofile(bin_path)

    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    try:
        def _chunk_iter():
            for s in range(0, len(mm), 5):
                yield mm[s : s + 5]

        with TokenRingBuffer(
            source=_chunk_iter(),
            capacity_tokens=64,
            auto_prefill_tokens=10,
            batch_size=1,
            seq_len=6,
            eos_token_id=eod,
            token_dtype="uint16",
            mask_eod_labels=True,
            return_doc_ids=True,
            append_eos=False,
            pin_memory=False,
        ) as rb:
            batches = list(rb)
            assert len(batches) == 2
            x0, y0, d0 = batches[0]
            assert x0.tolist() == [[100, 101, 102, eod, 200, 201]]
            assert y0.tolist() == [[101, 102, eod, -100, 201, 202]]
            assert d0.tolist() == [[1, 1, 1, 1, 2, 2]]
            assert verify_causal_label_alignment(x0, y0, ignore_index=-100) == "shifted"
            x1, y1, d1 = batches[1]
            assert x1.tolist() == [[203, eod, 300, 301, 302, 303]]
            assert y1.tolist() == [[eod, -100, 301, 302, 303, 304]]
            assert d1.tolist() == [[1, 1, 2, 2, 2, 2]]
    finally:
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()


def test_ring_buffer_pop_tokens_without_torch_uint16() -> None:
    import numpy as np
    import torch

    class _NoUint16TorchProxy:
        int32 = torch.int32
        int64 = torch.int64
        Tensor = torch.Tensor

        @staticmethod
        def from_numpy(arr: np.ndarray) -> torch.Tensor:
            if arr.dtype == np.uint16:
                raise TypeError("can't convert np.ndarray of type numpy.uint16")
            return torch.from_numpy(arr)

    rb = TokenRingBuffer(
        source=None,
        capacity_tokens=16,
        auto_prefill_tokens=0,
        token_dtype="uint16",
        pin_memory=False,
    )
    rb._torch = _NoUint16TorchProxy()
    rb._torch_ring_dtype = torch.int32
    rb._cuda_available = False
    rb.push([0, 42, 65_535])
    popped = rb.pop_tokens(3)
    assert popped.dtype == torch.int64
    assert popped.tolist() == [0, 42, 65_535]
