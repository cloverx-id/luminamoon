# Architecture & Hardware Acceleration

Technical architecture overview of **Lumina Moon (`luminamoon` `v2.1.4`, LuminaV Math `v2.0.0`)**, covering the unified cross-subsystem layout, the **LuminaV Optimizer** compute hierarchy, the **Lumina Moon Data Engine** text preprocessing and SIMD pipeline, practical workload selection, direct buffer memory protocols, and free-threaded Python (`abi3t` / PEP 803 for PEP 703) execution.

---

## 0. Unified System Architecture (`luminamoon` `v2.1.4`)

`luminamoon` is structured as three composable core subsystems (`luminamoon.data`, `luminamoon.nn`, `luminamoon.optimizer`), an offline/diagnostic CLI (`luminamoon.cli`), and an isolated opt-in research namespace (`luminamoon.experimental`) that reuses production primitives one-way without altering stable `2.x` contracts:

```mermaid
flowchart LR
    subgraph PY["Python Public Layer (Lazy PEP 562 Imports)"]
        DATA_PY["luminamoon.data\nDataPipeline, SequencePacker, TokenBatch"]
        NN_PY["luminamoon.nn\nRational Ra* Primitives, L1BatchNorm2d, QRoPE, ReversibleDKD, CausalMemoryTap"]
        OPT_PY["luminamoon.optimizer\nLuminaV, AutoTune, InBackwardController"]
        CLI_PY["luminamoon.cli\nhelp, doctor, setup"]
        EXP_PY["luminamoon.experimental (Opt-In)\nOne-Way Reuse -> Production"]
    end

    subgraph GPU["Python GPU Execution (CUDA / ROCm / XPU / MPS)"]
        NN_TRITON["Triton JIT Kernels (nn/kernels/) & cuBLAS LCE"]
        OPT_GPU["backends/gpu.py -> Triton JIT Multi-Tensor / PyTorch Eager + FSDP Sync"]
    end

    subgraph RUST["Shared Native Extension (_luminamoon_optimizer_rs, PyO3 abi3t, py.detach)"]
        DATA_RS["luminamoon-dataloader\nSIMD Clean, Quality, XXH3-128 WAL, StringTensor, LMDL v2"]
        OPT_RS["luminav-dispatch\nTriton AOT (266 ELF64) | CubeCL (opt-in) | Rayon SIMD | Scalar"]
    end

    DATA_PY -->|"TokenBatch (input_ids, doc_ids, pos_ids)"| NN_PY
    NN_PY -->|"Parameter Gradients"| OPT_PY
    DATA_PY --> DATA_RS
    NN_PY --> NN_TRITON
    NN_PY -->|"FP32 CPU SIMD / CubeCL"| OPT_RS
    OPT_PY -->|"GPU Tensors"| OPT_GPU
    OPT_PY -->|"Host CPU Tensors / NumPy"| OPT_RS
    EXP_PY -. "one-way reuse" .-> DATA_PY
    EXP_PY -. "one-way reuse" .-> NN_PY
    EXP_PY -. "one-way reuse" .-> OPT_PY
    CLI_PY -. "probes" .-> OPT_GPU
    CLI_PY -. "probes" .-> OPT_RS
```

For an interactive layer-by-layer schematic of the `luminamoon.nn` backbone and training loop, see the [Neural Architecture Explorer](../nn/architecture.md).

---

## 1. LuminaV Optimizer Architecture & Dispatch (`optimizer/`)

```mermaid
flowchart TD
    PyGPU["PyTorch GPU Tensors (CUDA / ROCm / XPU / MPS)"] --> GPUDir["Python GPU Dispatcher (backends/gpu.py + FSDP Sync)"]
    GPUDir --> TritonJIT["Triton JIT Multi-Tensor Kernels (CUDA / ROCm / XPU)"]
    GPUDir --> Eager["PyTorch Eager Fallback (Any PyTorch Device)"]

    PyCPU["PyTorch CPU Tensors (Host Memory)"] --> FFI["LuminaV PyO3 abi3t FFI (py.detach)"]
    NumPy["NumPy 2.x Arrays (Buffer Protocol)"] --> FFI
    FFI --> Dispatcher["Rust Hardware Capability Dispatcher (luminav-dispatch)"]
    Dispatcher --> TritonAOT["Triton AOT ELF64 GPU (CUDA / ROCm, N >= 16,384, cautious=True)"]
    Dispatcher --> CubeCL["CubeCL Portable GPU (WGPU/Vulkan/Metal/CUDA/HIP, N >= 16,384)"]
    Dispatcher --> SIMD["Rayon CPU SIMD (AVX-512 / AVX2 / NEON)"]
    Dispatcher --> Scalar["Reference Scalar Core (Fallback)"]

    TritonJIT & Eager & TritonAOT & CubeCL & SIMD & Scalar --> Math["CLM, TD-CLM & Buffer T (T1/T2) Update (Math v2.0.0)"]
```

### Optimizer Rust Workspace Crates (`optimizer/crates/`)

1. **`luminav-core`**: Mathematical formulas (CLM, TD-CLM, Buffer T `T1`/`T2`, CWD, RTV, opt-in pairwise Cayley `momentum_type="rpm"`, and `bound_floor` in `reference_cpu/{dual,t2,tdclm}.rs`), state structs (`ParamState`), mode enums (`config/{mod,modes}.rs`), 32-bit MurmurHash3-style spatial hashing (`_prng`) + 3D Weyl-Kronecker step offsets (`_prng_weyl`), and numeric conversions (`f32_to_f16_bits_rne`, `f16_bits_to_f32`).
2. **`luminav-simd`**: Explicit SIMD vectorization via x86_64 `__m512` (`AVX-512` F, DQ, BW, VL: 16 floats/register), `__m256` (`AVX2 + FMA`: 8 floats/register), and ARM64 `float32x4_t` (`NEON`: 4 floats/register), parallelized across CPU cores via Rayon (`ELEM_CHUNK_SIZE = 65,536`-element chunks in `src/parallel/mod.rs`).
3. **`luminav-cubecl`**: Optional CubeCL (`0.11.4`) portable GPU compute crate (`wgpu`, `vulkan`, `metal`, `cuda`, `hip`, `cpu` features) supporting all four optimizer modes (`Dual`, `TdClm`, `T1`, `T2`) and `luminamoon.nn` ops.
4. **`luminav-dispatch`**: Runtime hardware capability detector (`detect_hardware`) and dynamic router (`N >= 16,384` tries Triton AOT first when config matches the AOT `constexpr` profile, then CubeCL when compiled in, and falls back to Rayon CPU SIMD; `N < 16,384` runs directly on Rayon CPU SIMD).
5. **`luminav-triton-aot`**: Ahead-of-Time (AOT) kernel runner with 266 compiled GPU ELF64 binaries (14 kernels across 9 CUDA `sm_75..sm_121` and 10 ROCm `gfx908..gfx1250` targets), dynamic `libloading` CUDA (`nvcuda`) and ROCm HIP (`amdhip64_10` / `amdhip64_7`) driver bindings, and a standalone C-API (`optimizer/include/luminav_triton_standalone.h`). Precompiled AOT binaries target `cautious=True` and `momentum_type="standard"`, so default `v2.1.0` (`cautious=False`) runs automatically route to Triton JIT, CubeCL, or CPU SIMD.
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
3. **`dedup.rs`, `minhash.rs` & `minhash_oph.rs`**: 128-bit `XXH3-128` deduplication via SwissTable `IdentityBuildHasher` and $O(L + P)$ Densified One-Permutation Hashing (Shrivastava, ICML 2017) with parallel per-band LSH probing/insertion and zero-copy `StringTensor` support in `filter_batch`.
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
| `"triton"` | NVIDIA CUDA (`sm_75`–`sm_121`, 9 AOT targets) & AMD ROCm (`gfx908`–`gfx1250`, 10 AOT targets), plus Triton JIT (CUDA / ROCm / Intel XPU) | FP32, BF16, FP16 | Default GPU path for `LuminaV` and `luminamoon.nn` fused kernels. |
| `"cubecl"` | Optional opt-in Rust CubeCL (`wgpu`, Vulkan, Metal, CUDA, HIP, CPU) on host-backed CPU PyTorch tensors or NumPy arrays (not PyTorch GPU tensors; `execution="auto"` dispatches CubeCL when `N >= 16,384`) | FP32, BF16, FP16 | Portable GPU compute (Apple Silicon Metal, Vulkan, WGPU) from host buffers when compiled with CubeCL features. |
| `"simd"` | x86_64 (`AVX-512` F/DQ/BW/VL, `AVX2 + FMA`) & ARM64 (`NEON`) via Rayon | FP32, BF16, FP16 | CPU training, small tensors (`N < 16,384`), and standalone NumPy mode without PyTorch. |
| `"eager"` | Any PyTorch CPU / CUDA / ROCm / Intel XPU / MPS device | FP32, BF16, FP16 | Pure-PyTorch fallback for debugging or unsupported GPU architectures. |
| `"scalar"` | Any CPU architecture (reference Rust scalar loop) | FP32, BF16, FP16 | Reference parity checks and platforms without SIMD extensions. |

---

## 5. Practical Workload & Component Fit Matrix

Use this quick decision table to match common training or data workflows to the right `luminamoon` configuration without adopting unnecessary components:

| Workload Scenario | Recommended Components & Flags | Practical Caveats & Non-Goals | Recipe / Guide |
| :--- | :--- | :--- | :--- |
| **BF16 LLM Pretraining (Single-GPU or FSDP2/HSDP)** | `LuminaV(buffer=2, master_weights="none", cautious=False, stochastic_rounding=True)` (`buffer=1` for 50% lower state VRAM; `fsdp_sync=True` on FSDP2/HSDP; opt-in `tau` in `2.0–3.0` for high LR — note: raising `lr` alongside `tau` also scales effective decoupled weight decay `lr * weight_decay` unless `weight_decay` is scaled down proportionally) | Keep `fuse_tensors=False` on LLMs and FSDP2; leave `fsdp_sync=False` for replicated DDP; `attach_in_backward()` disables cross-rank `fsdp_sync` collectives inside hooks. | [05. Training Recipes](05_training_recipes.md#5-end-to-end-fsdp2-torchcompile-and-attach_in_backward-loop) |
| **FP16 Training on Non-BF16 GPUs (e.g. T4 `sm_75`)** | `LuminaV(buffer=2` or `1, master_weights="none"` or `"semi", stochastic_rounding=True)` + `torch.amp.GradScaler("cuda")` | Bitwise-BF16 state encoding protects optimizer states only; `GradScaler` is still required during `loss.backward()` so layer gradients do not underflow in FP16. | [02. User Guide](02_user_guide.md#fp16-training-and-gradscaler-language-and-vision-models) |
| **Vision / Diffusion Training (CNN, ViT, DiT)** | `LuminaV(buffer=1` or `2, bound_type="coordinate", cautious=False)` (`lam` in `0.1–0.3`; optional `fuse_tensors=True` for DRAM/TLB locality) | On small models fitting inside GPU L2 cache (e.g. `< 25M` params on L4 48 MB L2), Python host dispatch + richer ALU can offset VRAM bandwidth savings; profile on your model size. | [02. User Guide](02_user_guide.md#1-selecting-optimizer-buffer-modes-2-1-t2-t1) |
| **Crash-Resumable Streaming Corpus & SFT Packing** | `DataPipeline(packing="best_fit"` or `"continue", quality="fineweb", dedup="exact", checkpoint=...)` + `HashPinFilter` + `pipe.commit()` | Call `pipe.commit()` only after `torch.save()`; set `shift_labels=False` (or `batch.as_hf_inputs()`) for Hugging Face `AutoModelForCausalLM` to avoid double-shifting. | [05. Training Recipes](05_training_recipes.md#1-skip-already-trained-tokens-on-crash-or-resume) |
| **Zero-PyTorch Numerical / Custom CPU Training** | `LuminaV(np_params, execution="auto")` + `luminamoon.nn` core modules (standalone NumPy mode) | Requires contiguous `float32` / `float16` NumPy arrays and explicit `optimizer.step(grads=...)`; `attach_in_backward()` and extended `nn` modules (`QRoPE`, `ReversibleDKDStack`) require PyTorch. | [01. Getting Started](01_getting_started.md#quickstart-standalone-numpy-without-pytorch) |
| **High-Stakes Run Requiring Established Baselines** | Stick with `torch.optim.AdamW` and standard PyTorch layers (optionally pairing only `DataPipeline` or `LinearCrossEntropy`) | `luminamoon` modules are composable—adopt only the components verified on your own workload. | [General Q&A](../faq/README.md#when-should-i-not-use-luminamoon) |

---

## 6. CPython Stable ABI & Free-Threaded Runtime (`abi3t`)

The `luminamoon` binary wheel is compiled against CPython Stable ABI standards:

- **`abi3-py310`**: A single wheel compiled for Python 3.10 runs without recompilation across Python 3.10 through 3.15+.
- **`abi3t` (PEP 803)**: Stable ABI for Python 3.15+ free-threaded builds (PEP 703, `Py_GIL_DISABLED`; Python 3.13t/3.14t use per-version wheels). Both the Optimizer and Data Engine execute compute and data processing inside `py.detach()`, allowing multi-core execution without holding the GIL.

---

## 7. References

- **Optimizer Mathematical Foundations**: S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge Univ. Press, 2004 (Convex Combinations & Norm Triangle Inequality, Sec. 2.1.4, 3.1.5, App. A.1.2–A.1.3); T. Dozat, *ICLR Workshop*, 2016 (`Nadam`); I. Loshchilov and F. Hutter, *ICLR*, 2019 (`AdamW`); M. R. Zhang *et al.*, *NeurIPS*, 2019 (`Lookahead`); J. Zhuang *et al.*, *NeurIPS*, 2020 (`AdaBelief`); S. Taniguchi *et al.*, *NeurIPS*, 2024 (`ADOPT`); W. Jiang *et al.*, *NeurIPS*, 2024 (`Ada-STORM`); K. Liang *et al.*, *ICLR*, 2026 (`Cautious Optimizers`); L. Chen *et al.*, *ICLR*, 2026 (`Cautious Weight Decay`, `arXiv:2510.12402`); A. Brock *et al.*, *ICML*, 2021 (`AGC`).
- **Low-Precision, Kernel Compilation & Distributed Training**: S. Gupta *et al.*, *ICML*, 2015 (Stochastic Rounding); P. Zamirai *et al.*, *arXiv:2010.06192*, 2021 (`BFloat16`); T. Yu *et al.*, *ICML*, 2024 (`COLLAGE`); K. Ozkara *et al.*, *AISTATS*, 2025 (BF16 Stochastic Rounding); A. Molina *et al.*, *ICLR*, 2020 (Padé Activation Units); T. Dao *et al.*, *NeurIPS*, 2022 (`FlashAttention`); T. Zadouri *et al.*, *MLSys*, 2026 (`FlashAttention-4`, `arXiv:2603.05451`); P. Tillet *et al.*, *MAPL*, 2019 (Triton Compiler); Y. Zhao *et al.*, *PVLDB*, 2023 (`PyTorch FSDP`); W. Liang *et al.*, *ICLR*, 2025 (`TorchTitan` / FSDP2).
- **Data Engine String, Packing & Deduplication Structures**: T. Neumann and M. J. Freitag, *CIDR*, 2020 (Umbra 16-byte `StringView` prefix inlining); P. Pedreira *et al.*, *PVLDB*, 2022 (`Velox`); H. Ding *et al.*, *ICML*, 2024 (`Best-Fit Packing`, `arXiv:2404.10830`); A. Shrivastava, *ICML*, 2017 (Optimal Densification for One-Permutation Hashing); A. Z. Broder, *Compression and Complexity of Sequences*, 1997 (MinHash / shingling resemblance); G. Penedo *et al.*, *NeurIPS*, 2024 (`FineWeb`).
