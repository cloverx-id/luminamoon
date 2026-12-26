from __future__ import annotations

import pytest
import torch

from luminamoon.data import PackedByteTensor, StringTensor
from luminamoon.data.packed_bytes_triton import FNV1A_OFFSET_BASIS_U64, FNV1A_PRIME_U64


def _ref_fnv1a_i64(data: bytes, seed: int = 0) -> int:
    h = (FNV1A_OFFSET_BASIS_U64 ^ (seed & 0xFFFF_FFFF_FFFF_FFFF)) & 0xFFFF_FFFF_FFFF_FFFF
    for b in data:
        h = ((h ^ b) * FNV1A_PRIME_U64) & 0xFFFF_FFFF_FFFF_FFFF
    return h - (1 << 64) if h >= (1 << 63) else h


def test_packed_bytes_roundtrip_and_utf8() -> None:
    samples = ["", "Hello World!", "Halo Dunia 2026", "日本語テスト", "emoji\U0001f680\U0001f525", "A-Z_0-9"]
    st = StringTensor.from_list(samples)
    bt = st.to_packed_bytes()

    assert isinstance(bt, PackedByteTensor)
    assert len(bt) == len(samples)
    assert bt.device.type == "cpu"
    assert bt.offsets.dtype == torch.int32
    assert bt.payload.dtype == torch.uint8
    assert bt.to_strings() == samples
    assert bt.to_string_tensor().to_list() == samples
    assert bt.lengths().tolist() == [len(s.encode("utf-8")) for s in samples]


def test_packed_bytes_empty_batch() -> None:
    bt = PackedByteTensor.from_strings([])
    assert len(bt) == 0
    assert bt.total_bytes == 0
    assert bt.to_strings() == []
    dense, lens = bt.to_dense()
    assert dense.shape == (0, 0)
    assert lens.shape == (0,)
    assert bt.hash64().shape == (0,)
    assert bt.is_ascii().shape == (0,)
    assert int(bt.byte_histogram().sum().item()) == 0


def test_packed_bytes_dense_roundtrip_and_truncation() -> None:
    samples = ["alpha", "", "beta_gamma", "z"]
    bt = PackedByteTensor.from_strings(samples)
    dense, lens = bt.to_dense(pad_value=0)
    assert dense.shape == (4, 10)
    assert lens.tolist() == [5, 0, 10, 1]

    repacked = PackedByteTensor.from_dense(dense, lengths=lens)
    assert repacked.to_strings() == samples

    inferred = PackedByteTensor.from_dense(dense, pad_value=0)
    assert inferred.to_strings() == samples

    trunc_dense, trunc_lens = bt.to_dense(pad_value=32, max_len=4)
    assert trunc_dense.shape == (4, 4)
    assert trunc_lens.tolist() == [4, 0, 4, 1]
    assert PackedByteTensor.from_dense(trunc_dense, lengths=trunc_lens).to_strings() == [
        "alph",
        "",
        "beta",
        "z",
    ]


def test_packed_bytes_slicing_and_indexing() -> None:
    samples = ["zero", "one", "two", "three", "four"]
    bt = PackedByteTensor.from_strings(samples)

    sub = bt[1:4]
    assert isinstance(sub, PackedByteTensor)
    assert sub.to_strings() == ["one", "two", "three"]

    stepped = bt[0:5:2]
    assert stepped.to_strings() == ["zero", "two", "four"]

    row = bt[-1]
    assert isinstance(row, torch.Tensor)
    assert bytes(row.tolist()) == b"four"

    with pytest.raises(IndexError):
        _ = bt[99]


def test_packed_bytes_ascii_lower_is_ascii_hash_and_histogram() -> None:
    samples = ["HELLO World 123!", "café \u2615", "", "UPPER_lower"]
    bt = PackedByteTensor.from_strings(samples)

    lowered = bt.ascii_lower()
    assert lowered.to_strings() == ["hello world 123!", "café \u2615", "", "upper_lower"]

    assert bt.is_ascii().tolist() == [True, False, True, True]

    h0 = bt.hash64(seed=0)
    h42 = bt.hash64(seed=42)
    assert h0.dtype == torch.int64
    assert h0.tolist() == [_ref_fnv1a_i64(s.encode("utf-8"), seed=0) for s in samples]
    assert h42.tolist() == [_ref_fnv1a_i64(s.encode("utf-8"), seed=42) for s in samples]
    assert h0.tolist() != h42.tolist()

    hist = bt.byte_histogram()
    assert hist.shape == (256,)
    assert int(hist.sum().item()) == bt.total_bytes
    assert int(hist[ord("H")].item()) == 1


def test_packed_bytes_validation_errors() -> None:
    with pytest.raises(ValueError):
        PackedByteTensor(torch.tensor([1, 2], dtype=torch.int32), torch.zeros(2, dtype=torch.uint8))
    with pytest.raises(ValueError):
        PackedByteTensor(torch.tensor([0, 3, 2], dtype=torch.int32), torch.zeros(2, dtype=torch.uint8))
    with pytest.raises(ValueError):
        PackedByteTensor(torch.tensor([0, 5], dtype=torch.int32), torch.zeros(2, dtype=torch.uint8))
    with pytest.raises(TypeError):
        PackedByteTensor(torch.tensor([0, 2], dtype=torch.float32), torch.zeros(2, dtype=torch.uint8))
    with pytest.raises(TypeError):
        PackedByteTensor(torch.tensor([0, 2], dtype=torch.int32), torch.zeros(2, dtype=torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_packed_bytes_cuda_triton_parity() -> None:
    samples = ["", "Hello CUDA Triton 2026!", "Mixed UTF-8 日本語 \U0001f680", "A" * 2048, "short"]
    cpu_bt = PackedByteTensor.from_strings(samples, device="cpu")
    gpu_bt = cpu_bt.pin_memory().to("cuda", non_blocking=True)

    assert gpu_bt.device.type == "cuda"
    assert gpu_bt.ascii_lower().cpu().to_strings() == cpu_bt.ascii_lower().to_strings()
    assert gpu_bt.is_ascii().cpu().tolist() == cpu_bt.is_ascii().tolist()
    assert gpu_bt.hash64(seed=1337).cpu().tolist() == cpu_bt.hash64(seed=1337).tolist()
    assert gpu_bt.byte_histogram().cpu().tolist() == cpu_bt.byte_histogram().tolist()

    dense_gpu, lens_gpu = gpu_bt.to_dense(pad_value=0)
    dense_cpu, lens_cpu = cpu_bt.to_dense(pad_value=0)
    assert torch.equal(dense_gpu.cpu(), dense_cpu)
    assert torch.equal(lens_gpu.cpu(), lens_cpu)

    repacked_gpu = PackedByteTensor.from_dense(dense_gpu, lengths=lens_gpu)
    assert repacked_gpu.cpu().to_strings() == samples
