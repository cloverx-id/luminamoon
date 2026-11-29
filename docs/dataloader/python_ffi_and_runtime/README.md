# PyO3 FFI Bridge & Modular Python Runtime

[`data/src/py_bridge/`](https://github.com/cloverx-id/luminamoon/blob/main/data/src/py_bridge/mod.rs) (`mod.rs`, `state.rs`, `text.rs`, `pipeline.rs`, `wal.rs`) and the modular [`python/luminamoon/data/`](https://github.com/cloverx-id/luminamoon/blob/main/python/luminamoon/data/__init__.py) package connect the native Rust SIMD and columnar engine with Python under the CPython Stable ABI (`abi3-py310` and free-threaded `abi3t`).

---

## 1. Native PyO3 Classes & Functions (`data/src/py_bridge/`)

All native symbols are compiled into `_luminamoon_optimizer_rs` and loaded directly from the sibling native extension file in `python/luminamoon/data/_ffi.py` (without importing `luminamoon.optimizer` or `torch`):

| Rust PyO3 Symbol | Python Wrapper (`luminamoon.data`) | GIL Detached (`py.detach`) | Core Responsibility |
| :--- | :--- | :--- | :--- |
| `PyStreamCoordinate` | `StreamCoordinate` (`checkpoint.py`) | N/A (32B value) | 32-byte little-endian stream coordinate with `to_bytes()` / `from_bytes()`. |
| `PyStateTracker` | `StateTracker` (`checkpoint.py`) | Yes (`open`, `commit`) | 256-byte `LMDL v2` Dual-Slot Ping-Pong (`Slot A` / `Slot B`) atomic checkpoint manager (`read`, `update`, `commit`, `commit_up_to`, `rollback`). |
| `PyStreamDeduplicator` | `StreamDeduplicator` (`dedup.py`) | Yes (`filter_batch`, `save_wal`, `load_wal`) | Two-stage `xxh3_128` SwissTable deduplicator with $O(\Delta)$ `LMWL v2` WAL and per-batch `batch_id` staging/commit/rollback. |
| `PyMinHashDeduplicator` | `MinHashDeduplicator` (`minhash.py`) | Yes (`is_unique`, `similarity`, `filter_batch`) | Double-hashed MinHash LSH near-duplicate detector (adapted from Kirsch-Mitzenmacher) with auto-tuned bands. |
| `PyQualityFilter` | `QualityFilter` (`quality.py`) | Yes (`filter_flags`, `filter_batch`) | Parallel Rayon Shannon entropy, trigram repetition, and symbol ratio filter (`is_high_quality`, `metrics`, `filter_batch`). |
| `PyStringTensor` | `StringTensor` (`string_tensor.py`) | Yes (`hash_all`) | Dual-layout 16B `StringView16` + Arrow PyCapsule (`__arrow_c_array__`) and contiguous GPU buffer container. |
| `fused_pipeline_process_batch` / `_indexed` | `FusedPipeline` (`fused.py`) | Yes | Single-pass Rayon + SIMD text cleaning, quality filtering, and deduplication returning `StringTensor` (and surviving indices). |
| `serialize_table_to_bytes` | `serialize_to_*` (`serialization.py`) | Yes | 64-bit columnar serialization (`LargeUtf8`/`LargeBinary`) to Parquet (`PAR1`), Arrow IPC (`ARROW1`), and JSONL. |

---

## 2. Modular Pure-Python Fallback Layer (`python/luminamoon/data/fallbacks/`)

When running in environments without the compiled native binary, `_ffi.py` falls back to the modular `fallbacks/` subpackage:

- `cleaner.py`, `quality.py`, `dedup.py`, `minhash.py`, `masker.py`, `coordinate.py`, `tracker.py`, `string_tensor.py`, `fused.py`, `serialization.py`, and `helpers.py`.
- Preserves API and checkpoint compatibility (32-byte `StreamCoordinate` and 256-byte IEEE CRC32 `LMDL v2` checkpoints; pure-Python deduplication WAL uses the distinct `LMWP v2` BLAKE2b-128 magic to prevent silent cross-backend hash mixing).
