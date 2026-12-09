# Architecture & Hardware Acceleration

Technical architecture overview of **Lumina Moon (`luminamoon`)**, covering the **LuminaV Optimizer** compute hierarchy, the **Lumina Moon Data Engine** text preprocessing and SIMD pipeline, direct buffer memory protocols, and free-threaded Python (`abi3t` / PEP 803 for PEP 703) execution.

---

## 1. LuminaV Optimizer Architecture & Dispatch (`optimizer/`)

```mermaid
flowchart TD
    PyTorch["PyTorch Tensors (FP32 / BF16 / FP16)"] --> FFI["LuminaV PyO3 abi3t FFI"]
    NumPy["NumPy 2.x Arrays (Buffer Protocol)"] --> FFI
    FFI --> Dispatcher["Hardware Capability Dispatcher"]
    Dispatcher --> Triton["Triton AOT/JIT GPU (CUDA / ROCm)"]
    Dispatcher --> CubeCL["CubeCL Portable GPU (WGPU/Vulkan/Metal/CUDA/HIP, N >= 16,384)"]
    Dispatcher --> SIMD["Rayon CPU SIMD (x86_64 / ARM64, N < 16,384)"]
    Dispatcher --> Scalar["Reference Scalar Core (Fallback)"]
    Triton & CubeCL & SIMD & Scalar --> Math["CLM, TD-CLM & Triangle Family (T1/T2) Update"]
```

### Optimizer Rust Workspace Crates (`optimizer/crates/`)

1. **`luminav-core`**: Mathematical formulas (CLM, TD-CLM, Triangle Family `T1`/`T2`, CWD, RTV, and `bound_floor` in `reference_cpu/{dual,t2,tdclm}.rs`), state structs (`ParamState`), mode enums (`config/{mod,modes}.rs`), 32-bit MurmurHash3-style spatial hashing (`_prng`) + 3D Weyl-Kronecker step offsets (`_prng_weyl`), and numeric conversions (`f32_to_f16_bits_rne`, `f16_bits_to_f32`).
2. **`luminav-simd`**: Explicit SIMD vectorization via x86_64 `__m512` (`AVX-512` F, DQ, BW, VL: 16 floats/register), `__m256` (`AVX2 + FMA`: 8 floats/register), and ARM64 `float32x4_t` (`NEON`: 4 floats/register), parallelized across CPU cores via Rayon (`ELEM_CHUNK_SIZE = 2,097,152`-element chunks in `src/parallel/mod.rs`).
3. **`luminav-cubecl`**: Optional CubeCL (`0.11.4`) portable GPU compute crate (`wgpu`, `vulkan`, `metal`, `cuda`, `hip`, `cpu` features) supporting all four optimizer modes (`Dual`, `TdClm`, `T1`, `T2`) and `luminamoon.nn` ops.
4. **`luminav-dispatch`**: Runtime hardware capability detector (`detect_hardware`) and dynamic router (`N >= 16,384` tries Triton AOT first for all 4 buffer modes, then CubeCL when compiled in, and falls back to Rayon CPU SIMD; `N < 16,384` runs directly on Rayon CPU SIMD).
5. **`luminav-triton-aot`**: Ahead-of-Time (AOT) kernel runner with 182 compiled GPU ELF64 binaries (14 kernels across 8 CUDA `sm_75..sm_120` and 5 ROCm `gfx908..gfx1103` targets), dynamic `libloading` CUDA (`nvcuda`) and ROCm HIP (`amdhip64_10` / `amdhip64_7`) driver bindings, and a standalone C-API (`optimizer/include/luminav_triton_standalone.h`).
6. **`optimizer/src/` (`_luminamoon_optimizer_rs`)**: Shared PyO3 0.30.1 `abi3t` extension linking both the Optimizer and Data Engine crates, releasing the GIL via `py.detach()`.

---

## 2. Lumina Moon Data Engine Architecture & SIMD Core (`data/`)

```mermaid
flowchart TD
    Raw["Raw Text Batch / Document Stream"] --> Cleaner["1. TextCleaner (AVX-512 / AVX2 / NEON SIMD)"]
    Cleaner --> Quality["2. QualityFilter (Shannon Entropy & Symbol Ratio)"]
    Quality --> Dedup["3. StreamDeduplicator (XXH3-128 WAL) & MinHash"]
    Dedup --> Masker["4. PIIMasker (Code-Safe Sanitizer)"]
    Masker --> Tensor["5. StringTensor (StringView16 + Arrow PyCapsule / GPU)"]
    Tensor --> Export["Arrow IPC / Polars / PyTorch / SequencePacker"]
    Tensor --> Checkpoint["6. StateTracker (256B LMDL v2 Ping-Pong CRC32)"]
```

### Data Engine Rust Modules (`data/src/`)

1. **`constants.rs` & `error.rs`**: Centralized magic bytes, buffer bounds, and `DataLoaderError` with Damerau-Levenshtein suggestions (`did_you_mean`).
2. **`coord.rs` & `metadata.rs`**: 32-byte little-endian `StreamCoordinate` and 256-byte Dual-Slot Ping-Pong `LMDL v2` `.meta` checkpoints (`Slot A` / `Slot B` protected by IEEE CRC32, tracking `consumed_tokens`) with $O(\Delta)$ append-only `LMWL v2` `.dedup` logging.
3. **`dedup.rs` & `minhash.rs`**: 128-bit `XXH3-128` deduplication via SwissTable `IdentityBuildHasher` and double-hashed MinHash LSH (adapted from Kirsch-Mitzenmacher) with Rayon parallel `filter_batch`.
4. **`simd_cpu.rs` & `postprocess.rs`**: Self-contained CPU SIMD byte-scanning kernels (`AVX-512BW` 64-byte ZMM, `AVX2` 32-byte YMM, `ARM64 NEON` 16-byte) for whitespace trimming and newline normalization.
5. **`string_tensor.rs`**: Dual-layout container maintaining 16-byte Arrow `Utf8View`-aligned `StringView16` views (<= 12 bytes inline with 4-byte prefix comparison), Arrow C-Data Interface (`__arrow_c_array__`) PyCapsule export, and contiguous GPU flat offset (`uint32` in Rust/NumPy, `torch.int32` in PyTorch) + `uint8` UTF-8 payload buffers.
6. **`quality.rs`**: Parallel Rayon heuristic quality filter computing Shannon Character Entropy, trigram repetition fraction, and symbol-to-visible-character ratios (`symbols / visible`).
7. **`serialize.rs`**: GIL-detached 64-bit columnar serialization (`LargeUtf8` / `LargeBinary`) to Apache Arrow IPC, ZSTD Parquet, and NDJSON format buffers.
8. **`py_bridge/` (`mod.rs`, `state.rs`, `text.rs`, `pipeline.rs`, `wal.rs`)**: PyO3 (`abi3t`) bindings exposing `FusedPipeline`, `StringTensor`, `StateTracker`, `StreamDeduplicator`, `QualityFilter`, `MinHashDeduplicator`, and `serialize_table_to_bytes` with `py.detach()` GIL release.

---

## 3. Buffer & Memory Interoperability

1. **Optimizer Tensor Pointers**: Extracts raw host memory pointers directly via NumPy `__array_interface__['data'][0]` or PyTorch `tensor.data_ptr()`, validating C-contiguity and byte-range pointer anti-aliasing before mutating `&mut [f32]` slices in-place.
2. **Data Engine `StringTensor`**: Maintains 16-byte `Utf8View`-compatible `StringView16` views alongside contiguous offset (`uint32` via `to_numpy_gpu()`, `torch.int32` via `to_torch_gpu()`) + `uint8` UTF-8 payload buffers, exporting to Apache Arrow and Polars via `__arrow_c_array__` PyCapsules.

---

## 4. Hardware Support Matrix & Backend Selection

Use `luminamoon doctor` (or `LuminaV.detect_hardware()`) to verify which compute paths are active on a host before launching training.

| Backend (`execution=...`) | Supported Hardware / Targets | Precision Support | Typical Use Case |
| :--- | :--- | :--- | :--- |
| `"auto"` (default) | All hosts (benchmarks tail steps to choose fastest path) | FP32, BF16, FP16 | Recommended default for PyTorch and NumPy workloads. |
| `"triton"` | NVIDIA CUDA (`sm_75`–`sm_120`, 8 AOT targets) & AMD ROCm (`gfx908`–`gfx1103`, 5 AOT targets), plus Triton JIT (CUDA / ROCm / Intel XPU) | FP32, BF16, FP16 | Default GPU path for `LuminaV` and `luminamoon.nn` fused kernels. |
| `"cubecl"` | Optional opt-in Rust CubeCL (`wgpu`, Vulkan, Metal, CUDA, HIP, CPU) on host-backed CPU PyTorch tensors or NumPy arrays (not PyTorch GPU tensors; `execution="auto"` dispatches CubeCL when `N >= 16,384`) | FP32, BF16, FP16 | Portable GPU compute (Apple Silicon Metal, Vulkan, WGPU) from host buffers when compiled with CubeCL features. |
| `"simd"` | x86_64 (`AVX-512` F/DQ/BW/VL, `AVX2 + FMA`) & ARM64 (`NEON`) via Rayon | FP32, BF16, FP16 | CPU training, small tensors (`N < 16,384`), and standalone NumPy mode without PyTorch. |
| `"eager"` | Any PyTorch CPU / CUDA / ROCm / Intel XPU / MPS device | FP32, BF16, FP16 | Pure-PyTorch fallback for debugging or unsupported GPU architectures. |
| `"scalar"` | Any CPU architecture (reference Rust scalar loop) | FP32, BF16, FP16 | Reference parity checks and platforms without SIMD extensions. |

---

## 5. CPython Stable ABI & Free-Threaded Runtime (`abi3t`)

The `luminamoon` binary wheel is compiled against CPython Stable ABI standards:

- **`abi3-py310`**: A single wheel compiled for Python 3.10 runs without recompilation across Python 3.10 through 3.15+.
- **`abi3t` (PEP 803)**: Stable ABI for Python 3.15+ free-threaded builds (PEP 703, `Py_GIL_DISABLED`; Python 3.13t/3.14t use per-version wheels). Both the Optimizer and Data Engine execute compute and data processing inside `py.detach()`, allowing multi-core execution without holding the GIL.

---

## 6. References

- **Optimizer Mathematical Foundations**: S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge Univ. Press, 2004 (Convex Combinations & Norm Triangle Inequality, Sec. 2.1.4, 3.1.5, App. A.1.2–A.1.3); T. Dozat, *ICLR Workshop*, 2016 (`Nadam`); I. Loshchilov and F. Hutter, *ICLR*, 2019 (`AdamW`); M. R. Zhang *et al.*, *NeurIPS*, 2019 (`Lookahead`); J. Zhuang *et al.*, *NeurIPS*, 2020 (`AdaBelief`); S. Taniguchi *et al.*, *NeurIPS*, 2024 (`ADOPT`); W. Jiang *et al.*, *NeurIPS*, 2024 (`Ada-STORM`); K. Liang *et al.*, *ICLR*, 2026 (`Cautious Optimizers`); L. Chen *et al.*, *ICLR*, 2026 (`Cautious Weight Decay`, `arXiv:2510.12402`); A. Brock *et al.*, *ICML*, 2021 (`AGC`).
- **Low-Precision, Kernel Compilation & Distributed Training**: S. Gupta *et al.*, *ICML*, 2015 (Stochastic Rounding); P. Zamirai *et al.*, *arXiv:2010.06192*, 2021 (`BFloat16`); T. Yu *et al.*, *ICML*, 2024 (`COLLAGE`); K. Ozkara *et al.*, *AISTATS*, 2025 (BF16 Stochastic Rounding); A. Molina *et al.*, *ICLR*, 2020 (Padé Activation Units); T. Dao *et al.*, *NeurIPS*, 2022 (`FlashAttention`); T. Zadouri *et al.*, *MLSys*, 2026 (`FlashAttention-4`, `arXiv:2603.05451`); P. Tillet *et al.*, *MAPL*, 2019 (Triton Compiler); Y. Zhao *et al.*, *PVLDB*, 2023 (`PyTorch FSDP`); W. Liang *et al.*, *ICLR*, 2025 (`TorchTitan` / FSDP2).
- **Data Engine String, Packing & Deduplication Structures**: T. Neumann and M. J. Freitag, *CIDR*, 2020 (Umbra 16-byte `StringView` prefix inlining); P. Pedreira *et al.*, *PVLDB*, 2022 (`Velox`); H. Ding *et al.*, *ICML*, 2024 (`Best-Fit Packing`, `arXiv:2404.10830`); A. Kirsch and M. Mitzenmacher, *Random Struct. Algorithms*, 2008 (double hashing for Bloom filters, adapted for MinHash); A. Z. Broder, *Compression and Complexity of Sequences*, 1997 (MinHash / shingling resemblance); G. Penedo *et al.*, *NeurIPS*, 2024 (`FineWeb`).
