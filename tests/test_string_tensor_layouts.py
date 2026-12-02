from __future__ import annotations

from pathlib import Path
import sys
import time

# Ensure python workspace is on sys.path
ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    sys.path.insert(0, str(ROOT_PYTHON))

from luminamoon.data import (
    PIIMasker,
    QualityFilter,
    StreamDeduplicator,
    StringTensor,
    TextCleaner,
    data_cpu_isa,
)


def generate_corrupted_strings() -> list[str]:
    """Generate 100 noisy, malformed, and adversarial UTF-8 string samples."""
    samples: list[str] = []

    # 1. Newline and whitespace noise (20 samples)
    for i in range(20):
        crlf = "\r\n" * ((i % 5) + 1)
        tabs = "\t" * (i % 3)
        samples.append(f"{tabs}  Noisy text sample #{i} with CRLF breaks{crlf}   trailing spaces   ")

    # 2. Valid and truncated JSON payloads (20 samples)
    for i in range(20):
        if i % 2 == 0:
            samples.append(f'{{"payload": {{"content": "Extracted JSON text record #{i}\\r\\nwith inner CRLF"}}}}')
        else:
            samples.append(f'{{"broken_json": "record #{i}", "text": "Unclosed JSON text content')

    # 3. Repetitive low-entropy strings (15 samples)
    for i in range(15):
        char = chr(ord("a") + (i % 10))
        samples.append(char * (50 + i * 10))

    # 4. Short strings <= 12 bytes: exercises CPU inlined StringView vs GPU contiguous buffers (15 samples)
    short_items = [
        "", "ok", "err", "404_not_found", "simd", "gpu", "cpu_core", "a",
        "12_bytes_ok!", "inlined!", "test", "short_str", "nan", "null", "vulkan",
    ]
    samples.extend(short_items[:15])

    # 5. Strings with PII and bearer tokens (10 samples)
    for i in range(10):
        samples.append(
            f"User #{i} logged in with email test_{i}@example.org from IP 192.168.1.{i} "
            f"and token Bearer sk-abc1234567890def1234567890abcdef"
        )

    # 6. Near-duplicate pairs (10 samples = 5 pairs)
    for i in range(5):
        base = f"The quick brown fox jumps over the lazy dog in experiment #{i} at midnight."
        noisy = f"The quick brown fox jumps over the lazy dog in experiment #{i} at midnight!"
        samples.extend([base, noisy])

    # 7. Long symbol-dense payloads > 500 bytes (10 samples)
    for i in range(10):
        samples.append(f"LONG_BLOCK_#{i}: " + ("#$@!%^&*()_+~ " * 40) + f" End of block #{i}.")

    assert len(samples) == 100, f"Expected 100 samples, got {len(samples)}"
    return samples


def run_layout_verification() -> None:
    print("StringTensor Layout Verification: CPU StringView vs GPU Contiguous")

    isa = data_cpu_isa()
    print(f"Detected CPU ISA: {isa}\n")

    raw_samples = generate_corrupted_strings()
    total_raw_bytes = sum(len(s.encode("utf-8")) for s in raw_samples)
    print(f"[Dataset] {len(raw_samples)} samples ({total_raw_bytes:,} bytes, {total_raw_bytes / 1024:.2f} KB)\n")

    # 1. CPU StringView layout
    print("1. CPU StringView layout (inlined <= 12B + heap pool)")
    t0_st = time.perf_counter_ns()
    st_cpu = StringTensor(raw_samples)
    _ = st_cpu.is_inlined_mask()
    hashes = st_cpu.hash_all()
    filtered_prefix = st_cpu.filter_by_prefix("User")
    st_duration_us = (time.perf_counter_ns() - t0_st) / 1000.0

    print(f"  - Total strings: {len(st_cpu)}")
    print(
        f"  - Inlined strings (<= 12B): {st_cpu.inlined_count} / {len(st_cpu)} "
        f"({st_cpu.inlined_count / len(st_cpu) * 100:.1f}%)"
    )
    print(f"  - Heap pool strings (> 12B): {st_cpu.heap_count} / {len(st_cpu)}")
    print(f"  - Prefix 'User' matches: {len(filtered_prefix)}")
    print(f"  - Parallel XXH3-64 hashes: {len(hashes)}")
    print(f"  - CPU StringView time: {st_duration_us:.2f} us ({st_duration_us / 1000.0:.3f} ms)\n")

    # 2. GPU contiguous offsets + payload layout
    print("2. GPU contiguous layout (offsets + UTF-8 payload)")
    t0_gpu = time.perf_counter_ns()
    offset_bytes, payload_bytes = st_cpu.to_gpu_buffers()
    offsets = st_cpu.to_offsets()
    offsets_np, payload_np = st_cpu.to_numpy_gpu()
    torch_info = "PyTorch not installed (optional tensor view skipped)"
    try:
        offsets_torch, payload_torch = st_cpu.to_torch_gpu()
        torch_info = (
            f"offsets {offsets_torch.shape} ({offsets_torch.dtype}), "
            f"payload {payload_torch.shape} ({payload_torch.dtype})"
        )
    except ImportError:
        pass
    gpu_duration_us = (time.perf_counter_ns() - t0_gpu) / 1000.0

    print(f"  - Offsets buffer: {len(offsets)} elements ({len(offset_bytes)} bytes, uint32)")
    print(f"  - Payload buffer: {len(payload_bytes):,} contiguous UTF-8 bytes (uint8)")
    print(f"  - NumPy arrays: offsets {offsets_np.shape} ({offsets_np.dtype}), payload {payload_np.shape} ({payload_np.dtype})")
    print(f"  - PyTorch tensors: {torch_info}")
    print(f"  - GPU packing time: {gpu_duration_us:.2f} us ({gpu_duration_us / 1000.0:.3f} ms)\n")

    # 3. CPU cleaning and quality pipeline
    print("3. Cleaning, PII masking, quality filter, and deduplication")
    cleaner = TextCleaner(trim_whitespace=True, normalize_newlines=True, min_byte_len=1)
    quality = QualityFilter(min_entropy=1.5, max_repetition_ratio=0.4)
    dedup = StreamDeduplicator()
    masker = PIIMasker(mask_emails=True, mask_ips=True, mask_api_keys=True)

    t0_cpu = time.perf_counter_ns()
    cleaned_records = [s for s in (cleaner.clean_single(x) for x in raw_samples) if s is not None]
    masked_records = [masker.mask(s) for s in cleaned_records]
    quality_records = [s for s in masked_records if quality.is_high_quality(s)]
    unique_records = dedup.filter_batch(quality_records)
    dedup.commit()
    cpu_duration_us = (time.perf_counter_ns() - t0_cpu) / 1000.0

    print(f"  - Raw samples: {len(raw_samples)}")
    print(f"  - After cleaning and PII masking: {len(masked_records)}")
    print(f"  - Rejected by quality filter: {len(masked_records) - len(quality_records)}")
    print(f"  - Unique records retained: {len(unique_records)}")
    print(f"  - Pipeline time: {cpu_duration_us:.2f} us ({cpu_duration_us / 1000.0:.3f} ms)")
    print(f"  - Throughput: {len(raw_samples) / (cpu_duration_us / 1_000_000.0):,.0f} records/sec\n")

    # 4. CPU <-> GPU roundtrip parity check
    print("4. Roundtrip parity check (CPU StringView vs GPU offsets)")
    reconstructed_from_gpu = [
        payload_bytes[offsets[i] : offsets[i + 1]].decode("utf-8")
        for i in range(len(st_cpu))
    ]
    assert reconstructed_from_gpu == st_cpu.to_list()
    assert len(reconstructed_from_gpu) == len(st_cpu)
    print("  [PASS] All 100 strings sliced from GPU contiguous buffers match CPU StringView.")

    # 5. Layout comparison summary
    print("\nLayout Comparison: CPU StringView vs GPU Contiguous Offsets + Payload")
    print(f"{'Metric':<28} | {'CPU (StringView)':<22} | {'GPU (Contiguous)':<22}")
    print(f"{'Memory Representation':<28} | {'16B struct (inline/ref)':<22} | {'Dual buffer (u32 + u8)':<22}")
    print(f"{'Zero-Pointer Inline Count':<28} | {f'{st_cpu.inlined_count} / {len(st_cpu)} inlined':<22} | {'Flat offset indexing':<22}")
    print(f"{'Prefix / Vector Filter':<28} | {'4B prefix register':<22} | {'Coalesced byte buffer':<22}")
    print(f"{'Target Hardware':<28} | {'CPU L1/L2 cache':<22} | {'GPU VRAM / device':<22}")
    print(f"{'Measured Time':<28} | {f'{st_duration_us:.1f} us':<22} | {f'{gpu_duration_us:.1f} us':<22}")


if __name__ == "__main__":
    run_layout_verification()
