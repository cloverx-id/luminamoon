# Lumina Moon Software Changelog

All notable software, packaging, FFI, and infrastructure changes to the `luminamoon` monorepo and PyPI distribution (`pip install luminamoon`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

For the mathematical and kernel evolution of the **LuminaV Optimizer** specification (`v1.0.0` to `v2.0.0`), see [`LUMINAV_ALGORITHM_CHANGELOG.md`](LUMINAV_ALGORITHM_CHANGELOG.md).

---

## [Unreleased]

---

## [2.1.4rc2] - 2026-12-30

Second release candidate (`2.1.4rc2`) for the `2.1.x` line introducing the unified `Lune` data container family (`.lune`, `LuneString`, `LuneImage`), Rust/Python tokenizers (`FastBPETokenizer` with SuperBPE and linear-time `BacktrackBpe`, plus `UnigramTokenizer`), `PackedByteTensor`, `PreTensorPrefetcher`, `DistributedShardPlanner`, `TokenRingBuffer` upgrades, `L1BatchNorm2d` and `Buffer T` naming alignment, and the `08. Naming & Attribution` documentation page.

### Pre-Release Installation
Because `2.1.4rc2` is a pre-release, `pip install luminamoon` skips it by default. Install this release candidate explicitly with:

```bash
pip install --pre --upgrade luminamoon==2.1.4rc2
```

Or with `uv`:

```bash
uv pip install --pre luminamoon==2.1.4rc2
```

### Added
- **Unified `Lune` Container Family (`luminamoon.data`, `#318`, `#309`, `#293`)**:
  - Added `LuneString` (replacing deprecated `StringTensor`), `LuneImage`, and the seekable binary `.lune` container (`LuneWriter`, `LuneReader`, `is_lune_file`) unifying text, tokens, encoded image blobs, raw RGB vision shards (`ImageShard` / `RawRgbImage`), and multimodal records.
  - Added `PackedByteTensor` with Triton CUDA kernels (`#311`), dual-stage RAM-to-GPU `PreTensorPrefetcher` (`#310`), `DistributedShardPlanner`, `RemoteRangeReader`, and `PartitionedHashDeduplicator` (`#312`), plus `uint16` storage, EOD label masking, and `doc_ids` on `TokenRingBuffer` (`#319`).
- **Rust & Python Tokenizers (`luminamoon.data`, `#294`, `#295`, `#296`, `#302`, `#307`, `#308`)**:
  - Added `FastBPETokenizer` operating directly over `LuneString`, with Unicode normalization, `<0xNN>` hex byte fallback, standalone digit/punctuation splitting, `.tiktoken` loading, HF JSON export/import, `encode_with_offsets`, two-stage SuperBPE training, and a linear-time `BacktrackBpe` encoder with an $O(N \log N)$ heap fallback.
  - Added `UnigramTokenizer` with Double-Array Viterbi, FFBS subword regularization, SentencePiece Proto2 I/O, HF JSON export/import, and EM trainer.
- **GPU Kernel & Experimental FP16 Upgrades (`luminamoon.nn`, `luminamoon.experimental`, `#304`, `#313`, `#315`, `#316`)**:
  - Added 2D-tiled cuBLAS hybrid `Flash-RaAttention` and `doc_ids` tile skipping for long contexts on pre-Ampere GPUs (`sm_70`/`sm_75`) with tile-normalized Pass 2 accumulation to prevent FP16 overflow (`#315`).
  - Kept `LinearCrossEntropy` FP16 `dW` GEMM on Tensor Cores for `M > 4096` (`#304`).
  - Fused FP16-E8M0 `PrecisionWrapper` scaling into Triton kernels (`#313`) and added opt-in `LuminaVFP16FusedExperimental` + `FusedFP16GradScaler` under `luminamoon.experimental.optimizer` (`#316`).
- **Naming, Attribution & Documentation (`#320`, `#321`, `#322`, `#323`, `#324`)**:
  - Added `docs/en/08_naming_and_attribution.md` in the User Guide explaining project, package, optimizer, neural layer, and data engine naming principles and primary-source attribution.
  - Added the `README.md` branch snapshot notice pointing to versioned GitHub Pages documentation (`2.0`, `2.1`, and temporary `2.x-rc` slots), and synced the 17 unified SVG diagrams and `stage_versioned_docs.py` patch-RC fix into `development`.

### Changed & Deprecated
- **`RaBatchNorm2d` -> `L1BatchNorm2d` (`luminamoon.nn`, `#322`)**: Renamed `RaBatchNorm2d` to `L1BatchNorm2d` to match Wu et al. (IEEE TNNLS 2019, Alg. 1 `L1BN`) directly. `RaBatchNorm2d` remains exported as a deprecated alias (with `isinstance`/`issubclass` working both ways and `pickle`/`torch.save` support) through `2.5.0`.
- **`StringTensor` -> `LuneString` (`luminamoon.data`, `#318`)**: `StringTensor` and `return_string_tensor` emit `DeprecationWarning` naming `LuneString` / `return_lune_string` and remain supported through `2.5.0`.
- **API 2.0 Deprecation Window (`#318`)**: Documented a minimum 3-minor compatibility window (`2.<minor>.x`) for deprecated public symbols; warnings can be silenced via `LUMINAMOON_SUPPRESS_WARNINGS=1`.
- **Documentation Framing (`#321`, `#322`)**: Reframed `"Triangle Family"` to `Buffer T` (`buffer="T1"`, `"T2"`) and retired the package-wide `"Ra-Family"` umbrella label in favor of `luminamoon.nn` (*Neural Network Components*, reserving **rational `Ra*` primitives** for the algebraic subset).

### Fixed
- **Stability & Correctness Fixes (`luminamoon.data`, `luminamoon.nn`, `luminamoon.experimental.nn`)**:
  - Fixed a consumer deadlock in `PreTensorPrefetcher.close()` by posting a terminal wake-up sentinel to `_ram_queue` on shutdown.
  - Preserved `bos_id`, `eos_id`, `pad_id`, `lowercase`, and `remove_extra_whitespaces` in `UnigramTokenizer.to_json()`/`from_json()` and `unk_id`, `bos_id`, and `eos_id` in `FastBPETokenizer.to_json()`/`from_json()`.
  - Released staged `.lune.tmp` handles immediately on exception in `LuneWriter.__exit__` via `abort()`.
  - Guarded `_DeprecatedStringTensorMeta` against matching unrelated user subclasses, added topology mismatch validation to `DistributedShardPlanner.load_state_dict()`, rejected non-finite scores in `UnigramTokenizer.from_parts()`, added overlap checks to `PyLuneImage::copy_into_ptr`, handled empty `LuneImage.to_numpy()`, added `int32` bounds checks in `TokenRingBuffer`, added a one-time CUDA `q_chunk_size` warning in `ra_attention`, and resolved 2 local Pyright typing issues in `experimental/nn/` kernels.

---

## [2.1.4rc1] - 2026-12-24

Pre-release candidate (`2.1.4rc1`) for the `2.1.x` line introducing broad GPU (Triton / CUDA / ROCm), CPU (AVX-512 SIMD), and `luminamoon.data` throughput upgrades across `luminamoon.nn`, `luminamoon.experimental.nn`, `luminamoon.optimizer`, and `luminamoon.data` without changing `LuminaV.MATH_VERSION` (`2.0.0`), existing public defaults, or numerical parity.

### Pre-Release Installation
Because `2.1.4rc1` is a pre-release, `pip install luminamoon` skips it by default. Install this release candidate explicitly with:

```bash
pip install --pre --upgrade luminamoon==2.1.4rc1
```

Or with `uv`:

```bash
uv pip install --pre luminamoon==2.1.4rc1
```

> **Internal Measurement Notice:** All latency, bandwidth, and throughput numbers reported below are **internal engineering measurements** collected on specific test hardware (single NVIDIA L4 `sm_89` 24 GB GDDR6 with PyTorch `2.14.1+cu130` and Triton `3.8.0`; Linux Xeon 12-vCPU AVX-512 and local 12-thread x86_64 AVX-512 CPUs) during development verification. They are **not published or standardized public benchmarks**, and actual results vary by GPU/CPU architecture, batch size, sequence length, data distribution, and software stack.

### Added
- **Triton AOT ELF64 Targets (`optimizer/crates/luminav-triton-aot/`)**: Compiled and registered Triton AOT ELF64 binaries for `sm_121` and 5 ROCm targets (`#259`).
- **`torch.compile(fullgraph=True)` Custom Ops & NHWC Kernels (`python/luminamoon/nn/`)**: Added `@torch.library.triton_op` wrappers for core `luminamoon.nn` Triton kernels and `channels_last` (NHWC) Triton paths for `RaBatchNorm2d` (`#261`).
- **AVX-512 CPU SIMD Kernels (`optimizer/crates/luminav-simd/`, `optimizer/src/`)**: Added AVX-512 CPU kernels for Ra-Family layers (`RaNorm`, `DynamicRaTanh`, `RaTanh`, `RaGELU`, `ra_glu`, `ra_swiglu`, `pos_ra_gate`, `ra_softmax`, `DynamicRaErf`, `HadamardRaNorm`, `quantize_e8m0_tensor`, `quantize_fp4_2d_block`, `TMac2BitLinear`), QRoPE with coarse Rayon chunking, and tuned `LuminaV` parallel chunking (`#268`, `#269`, `#270`).
- **Zero-Copy `StringTensor` Support Across `luminamoon.data` (`data/src/`, `python/luminamoon/data/`)**: Added zero-copy `StringTensor` input/output paths for `fused_pipeline_process_batch`, `QualityFilter.filter_batch`, `QualityFilter.filter_flags`, and `MinHashDeduplicator.filter_batch`, while keeping full `list[str]` compatibility (`#271`, `#278`).
- **GPU Eager Fallback Warning (`python/luminamoon/optimizer/backends/`)**: Emits a one-time warning when `execution="auto"` falls back to eager PyTorch on GPU tensors because Triton is unavailable (`#260`).

### Changed
- **Fused SM-Agnostic GPU Kernels for `luminamoon.nn` & `luminamoon.experimental.nn` (`#262`, `#263`, `#264`, `#265`, `#266`, `#273`, `#274`, `#275`)**:
  * Fused elementwise, normalization, gating, softmax, and batch-norm kernels across `luminamoon.nn` and `luminamoon.experimental.nn` (`RaNorm`, `DynamicRaTanh`, `RaTanh`, `RaGELU`, `ra_glu`, `ra_swiglu`, `pos_ra_gate`, `ra_softmax`, `RaBatchNorm2d` NCHW/NHWC, `DynamicRaErf`, `ra_erf`, `HadamardRaNorm`, `DistanceDecayBias`, `quantize_e8m0_tensor`, `quantize_fp4_2d_block`).
  * Optimized `QRoPE` (`128-bit` vectorization and shared-trig 4-head reuse), `FlashRaAttention` (unblocked `num_stages` pipelining in Pass 2 and inference `save_stats=False` fast path while preserving $O(N)$ SRAM memory), `RaMoE` (SM-aware grouped GEMM), `LinearCrossEntropy` (hardware `exp2`/`log2` and autotuned chunking), `QuaternionLinear` (single-pass fused Hamilton 4x4 expand and backward fold), and `quantize_e8m0_tensor` FP8 (Triton `tl.float8e4nv` with RTNE rounding plus `sm_89+` `torch._scaled_mm` fast path).
- **Optimizer Kernel & PyTorch 2.14 Compatibility (`#267`, `#274`)**:
  * Avoided BF16 stochastic-rounding conversion overhead and unintended FP64 literal promotion in `LuminaV` Triton kernels, and opted into `torch.optim.preserve_state_dtype_on_load()` when available to silence PyTorch 2.14+ `load_state_dict` `FutureWarning`s.
- **High-Throughput `luminamoon.data` Pipeline (`#271`, `#272`, `#276`, `#277`, `#278`, `#279`)**:
  * Replaced $O(L \cdot P)$ MinHash with Densified One-Permutation Hashing ($O(L + P)$), parallel per-band LSH probing/insertion with `IdentityU64Hasher`, and zero-copy `StringTensor` support.
  * Fused ASCII `QualityFilter` statistics into a single byte pass with a stack-backed streaming 64-bit trigram repetition filter (promoting to `HashSet<u64>` above 256 unique trigrams).
  * Stored `SequencePacker` segments as 1D `int64`/`bool` NumPy arrays, replaced front-slicing with `collections.deque`, and skipped unused `snapshot_state()` serialization on `pop_ready_batches` / `flush`.

### Internal Verification Summary (Not Published Benchmarks)

#### GPU Kernels (NVIDIA L4 `sm_89`, 24 GB GDDR6, `48 MB` L2)

| Workload | Internal Measurement | Reference / Notes |
| :--- | :--- | :--- |
| Memory-bound `RaNorm`, `DynamicRaTanh`, `RaGELU`, `HadamardRaNorm`, `ra_softmax` (`256 MB` GDDR6 sweep) | `233.6–239.2 GB/s` | `101.2%–103.6%` of `torch.copy_` ceiling (`231.0 GB/s`) |
| `LuminaV` (`FP32`, `BF16` `none`/`semi`/`full`/`buf=1`, `FP16`) | `90.2%–92.6%` ceiling (`BF16 buf=1`: `1.290 ms`) | vs. `AdamW(fused=True)` `3.540 ms`, `0` `FutureWarning`s |
| `quantize_e8m0_tensor` FP8 (`4096^2`) | `8.129 ms` -> `0.418 ms` (`240.9 GB/s`) | `19.5x` faster |
| `QuaternionLinear (4096, 2048^2)` vs. `nn.Linear` | `1.01x` (FP16), `1.02x` (BF16), `1.04x` (TF32) | Single-pass fused Hamilton expand + backward fold |
| `ra_attention` Causal (`T=2048`) vs. PyTorch SDPA | `1.32x` (BF16), `1.46x` (FP16), `0.48x` (TF32) | `2.07x` faster than SDPA in TF32; $O(N)$ SRAM footprint |
| 12-layer `135.3M` BF16 decoder (WikiText-2 raw, `B=8, T=512`) | `s10=4.031 -> s50=2.312` | vs. PyTorch baseline `s10=5.188 -> s50=2.359`; `5/5` odd-shape parity & `5/5` `torch.compile(fullgraph=True)` PASS |

#### CPU `luminamoon.data` Throughput (`4,000` 1 KB docs / `512k` `int64` tokens)

| Workload | Before | `2.1.4rc1` (Colab Xeon 12-vCPU) | `2.1.4rc1` (Local 12-thread CPU) |
| :--- | :--- | :--- | :--- |
| `fused_pipeline(StringTensor)` | — | `3,886 MB/s` | `3,125 MB/s` |
| `MinHashDeduplicator (p=128, StringTensor)` | `56–74 MB/s` | `1,014.4 MB/s` | `1,843.3 MB/s` |
| `MinHashDeduplicator (p=64, StringTensor)` | `95–98 MB/s` | `1,449.8 MB/s` | `1,744.0 MB/s` |
| `QualityFilter (StringTensor)` | `397–408 MB/s` | `703.6 MB/s` | `1,101–1,347 MB/s` |
| `TokenRingBuffer` | — | — | `1,650.2 MB/s` (`206.3 Mtok/s`) |
| `SequencePacker (512k -> 2048)` | `207.97 ms` (`2.46 Mtok/s`) | — | `17.04 ms` (`30.05 Mtok/s` `best_fit`) / `13.78 ms` (`37.17 Mtok/s` `concat`) |

---

## [2.1.3] - 2026-12-15

Patch release for the `2.1.x` line fixing multi-GPU CUDA context overwriting in the Rust `CudaDriver` probe/execution path, adding scoped device restoration for `HipDriver`, and avoiding unnecessary Rust GPU driver probing on explicit CPU and PyTorch accelerator paths (such as DeepSpeed ZeRO CPU-Offload) without changing `LuminaV.MATH_VERSION` (`2.0.0`), public API signatures, defaults, or numerical parity.

### Fixed
- **Multi-GPU CUDA & HIP Context/Device Isolation (`optimizer/crates/luminav-triton-aot/src/{cuda_context,cuda_driver,hip_context,hip_driver,lib}.rs`)**:
  * Updated `CudaDriver::probe()` to inspect the calling thread's active CUDA context/device (`cuCtxGetCurrent` / `cuCtxGetDevice`, and sole active primary context via `cuDevicePrimaryCtxGetState`, falling back to ordinal `0` when no active context device is resolved) and deferred `cuDevicePrimaryCtxRetain` until the first GPU operation so hardware probing creates zero CUDA contexts and allocates zero VRAM on any rank.
  * Added an RAII `ScopedCudaContext` guard around `CudaDriver` memory, transfer, kernel launch, and module-unload operations (requiring `cuCtxGetCurrent` and gating free/unload calls on successful context entry) so the caller thread's prior CUDA context is restored on exit.
  * Added an analogous RAII `ScopedHipDevice` guard around `HipDriver` operations so multi-GPU ROCm ranks keep their active HIP device binding, along with Rust unit tests covering CUDA and HIP device selection, restoration, and error paths.
- **Skip Unnecessary Rust GPU Probing & Scope Triton Probe Context (`python/luminamoon/optimizer/backends/{probe,autotune}.py`, `tests/test_core_module_regressions.py`)**:
  * Updated `dispatch_cpu_batch()` to call `detect_hardware()` only when the Rust extension is active and `execution` is `"cubecl"`, non-deterministic `"triton"`, or unresolved `"auto"`, avoiding unnecessary GPU driver probing on explicit `"simd"`, `"scalar"`, and `"eager"` CPU steps (including DeepSpeed ZeRO CPU-Offload).
  * Skipped `detect_hardware()` in `resolve_auto_execution()` and `benchmark_backends()` when optimizing PyTorch CUDA/XPU tensors (whose candidate specs do not use Rust host hardware metadata), and scoped `probe_triton_runtime()` kernel execution inside `_get_device_context(target_dev)`.
  * Added regression tests verifying that explicit CPU modes and CUDA `execution="auto"` do not invoke `detect_hardware()`, and that `detect_hardware()` preserves the active CUDA device on multi-GPU hosts.

---

## [2.1.2] - 2026-12-14

Patch release for the `2.1.x` line making distributed `execution="auto"` resolution rank-local, adding direct CPU checkpoint export (`state_dict(to_cpu=True)`) with FSDP2 `DTensor` reload support, and updating Triton 3.9/3.10 FP fusion flags without changing `LuminaV.MATH_VERSION` (`2.0.0`), defaults, or numerical parity.

### Fixed
- **Local Per-Rank `execution="auto"` & Distributed Benchmark Guards (`python/luminamoon/optimizer/backends/autotune.py`, `python/luminamoon/optimizer/{luminav,in_backward}.py`, `tests/test_autotune.py`, `tests/test_core_module_regressions.py`)**:
  * Removed the implicit default-group `dist.broadcast_object_list()` call from `resolve_auto_execution()` so rank-local optimizers and asymmetric pipeline or shard groups do not trigger unexpected NCCL collectives while `torch.distributed` is initialized.
  * Checked per-group resolved gradients in `LuminaV.step()` so empty `grads` containers (`{}` or `[None]`) do not trigger auto-execution benchmarking on inactive groups, and removed the stale `is_dist_auto` forced auto-resolve branch in `in_backward.py`.
  * Included `cautious` and `fused_single_pass` in auto-execution and `benchmark_backends()` cache keys, routed `DTensor` inputs in `benchmark_backends()` to `strategy="budgeted"`, and broadcast rank-0 exceptions during `benchmark_backends(..., distributed_sync=True)` so non-zero ranks fail fast instead of hanging.
- **Triton 3.9/3.10 FP Fusion Flags & Private Re-Export Imports (`python/luminamoon/experimental/{nn,optimizer}/kernels.py`, `python/luminamoon/optimizer/backends/triton/__init__.py`, `tests/test_{low_precision_stability,nn_qrope_2d_positions,nn_rafa_schedule}.py`)**:
  * Passed `enable_fp_fusion=True` explicitly in the remaining experimental Triton H16 and T2-L1 kernel launches and offline PTX compile tests, silencing Triton 3.9's `TRITON_DEFAULT_FP_FUSION` default-change warning ahead of Triton 3.10.
  * Imported the three private multi-tensor Triton kernels in `optimizer/backends/triton/__init__.py` directly from `.multi_tensor_kernels` to resolve Pyright private-import errors when `torch` is installed.

### Added
- **Direct CPU State Export & `DTensor` Reload (`python/luminamoon/optimizer/{luminav,state}.py`, `tests/test_autotune.py`)**:
  * Added keyword-only `to_cpu: bool = False` to `LuminaV.state_dict()` and `export_state_dict()`. When `to_cpu=True`, Torch state tensors and cleaned scratch buffers are copied directly to detached CPU buffers (`detach().to("cpu", copy=True)`, unwrapping `DTensor` local shards when present) without cloning full optimizer state on GPU first.
  * Added `DTensor` local shard-shape validation and `from_local(...)` re-wrapping on reload inside `import_state_dict()` and `ensure_param_state()`, plus local unwrapping during FP16 Bitwise-BF16 state dtype conversion.

---

## [2.1.1] - 2026-12-10

Patch release for the `2.1.x` line improving Triton multi-tensor GPU occupancy and reducing per-step Python/CUDA host overhead without changing `LuminaV.MATH_VERSION` (`2.0.0`), public API signatures, defaults, or numerical parity.

### Changed
- **Triton Multi-Tensor Occupancy & Flat Dispatch (`python/luminamoon/optimizer/backends/triton/{multi_tensor,multi_tensor_kernels,__init__}.py`, `tests/test_optimizer_parity.py`)**:
  * Added a one-block-per-CTA multi-tensor Triton kernel (`_lumina_multi_tensor_step_flat_kernel`) for parameter groups that do not require per-tensor EMA reductions (`not fused_ema and not opts.needs_ema_sync`, covering default `cautious=False` with `bound_type="coordinate"` or `bound=False`), reducing `sm_89` BF16 register usage from 110 (`CLM B2`) and 80 (`TD-CLM B1`) to 40 registers per thread.
  * Updated the persistent multi-tensor kernel configuration from `BLOCK_SIZE=2048` (`8` warps) to `512` (`4` warps), hoisted per-tensor PRNG seed and Weyl offset derivations outside the inner block loop, raised the persistent grid cap to `8x` SM count, and moved multi-tensor Triton kernel definitions into `multi_tensor_kernels.py`.
  * Extended offline PTX compilation tests across `sm_75`, `sm_80`, `sm_89`, and `sm_90`, and added routing tests covering flat versus persistent dispatch.
- **Per-Step Host & Scratch Reset Overhead (`python/luminamoon/optimizer/{state,validation}.py`, `python/luminamoon/optimizer/backends/autotune.py`)**:
  * Tracked EMA-active parameter IDs on the optimizer so `ensure_param_state` resets `scratch[3:4]` and `scratch[4:5]` only when toggling off cautious or radial modes, avoiding up to $2N$ per-step `fill_` launches during steady-state non-cautious, non-radial steps (e.g., 544 `fill_` launches per step on `SmolLM2-135M`).
  * Checked the resolved auto-execution cache before scanning all parameters in `resolve_auto_execution`, and added a fast Torch dtype set check in `_validate_supported_dtype` while preserving `ValueError` validation for malformed dtype attributes.
  * In internal single-GPU NVIDIA L4 microbenchmarks on `SmolLM2-135M` (`134.5M` params, `BF16`, `cautious=False`, `bound_type="coordinate"`), median `opt.step()` time moved from `16.58 ms` to `9.12 ms` (`TD-CLM B1`) and from `19.06 ms` to `11.95 ms` (`CLM B2`).

---

## [2.1.0] - 2026-12-09

Minor release updating the default `cautious` setting in `LuminaV` from `True` to `False`, expanding one-way production primitive reuse across `luminamoon.experimental`, and adding three opt-in `v2.1` research modules without changing `LuminaV.MATH_VERSION` (`2.0.0`) or existing `2.0` public signatures.

### Changed
- **`LuminaV` Default `cautious` Changed to `False` (`python/luminamoon/optimizer/{constants,config}.py`, `python/luminamoon/cli.py`, `optimizer/crates/luminav-core/src/config/mod.rs`, `optimizer/src/python_ffi/config_parser.rs`)**: Changed `DEFAULT_CAUTIOUS`, `LuminaVConfig::default().cautious`, and fallback config lookups from `True` to `False` so large-vocabulary language model runs avoid excessive masking on sparse embedding rows. With default `bound_type="coordinate"`, `cautious=False` disables `needs_ema_sync` and runs an elementwise single-pass update with zero global reductions, zero EMA lag, and zero statistics `all_reduce` under FSDP2. Pass `cautious=True` explicitly to keep `v2.0.x` behavior. Documented practical `lam` tuning in `[0.1, 0.3]` (default `0.3`), opt-in `tau` in `[2.0, 3.0]` for high-LR LLM pretraining (default `0.8`), and `v2.0.x -> v2.1.0` migration notes in `docs/en/07_migration_and_cli.md`.
- **One-Way Production Reuse in `luminamoon.experimental` (`python/luminamoon/experimental/optimizer/`, `optimizer/crates/luminav-experimental/`)**:
  * Delegated eligible non-2D parameters in `LuminaVHybridSpectralExperimental` to a managed production `LuminaV(buffer="t2")` instance (`non_2d_backend="luminav"`, exposed via `.aux_optimizer`) with state preservation across `add_param_group` / `load_state_dict`, optional `l1_sphere_radius` projection on delegated 2D+ tensors, and `"eager"` opt-out.
  * Aligned `LuminaVL1Experimental` Triton and eager stochastic rounding with the production 3D Weyl-Kronecker PRNG (`_sr_bf16_bits`, `_sr_fp16_bits`, `_sr_quantize`), added NaN-preserving non-SR BF16/FP16 clamping, and separated fused-bucket PRNG seeds.
  * Linked `luminav-experimental` one-way to `luminav-core` for scalar gradient sanitization and decoupled weight decay, aligned AVX-512 `fp8_simd.rs` gradient sanitization, E8M0 exponent clamping `[-126, 126]`, CWD sign comparisons, and `>= 1e37` reciprocal saturation, and added an AST test enforcing one-way `experimental -> production` imports.

### Added
- **Opt-In `v2.1` Research Modules in `luminamoon.experimental` (`python/luminamoon/experimental/{nn/dynamic_erf,optimizer/tdclm_v21,data/adaptive_filter}.py`, `docs/en/06_experimental.md`)**:
  * `luminamoon.experimental.nn`: Added `ra_erf` and `DynamicRaErf` (Abramowitz & Stegun 7.1.27 rational `erf` approximation with zero `exp`/`erf`/`sqrt`, $|\epsilon| \le 5 \times 10^{-4}$, $C^1$ smoothness at $x = 0$, reusing validation and casting helpers from `DynamicRaTanh`).
  * `luminamoon.experimental.optimizer`: Added `LuminaVExperimentalV21` testing `cautious: bool | Literal["off", "full", "momentum"] = False` (discrete-time adaptation of continuous-time Liang et al., ICLR 2026 Eq. 5), decoupled `beta2_state` in `buffer="1"` (aligned with production `LuminaV(buffer="t1")`), bounded zero-memory weight error-feedback (`eco_feedback`, `eco_alpha=0.25`, default `False`), and configurable pure-FP16 `fp16_b_safe_ratio` / `fp16_b_safe_floor`, reusing production `_sr_quantize` and `_rational_bound_torch`.
  * `luminamoon.experimental.data`: Added `AdaptiveQualityFilter` (Velox Sec. 4.3.1 / 4.5.1 cost-and-selectivity conjunction reordering with atomic tuple replacement and thread-safe counters) wrapping production `QualityFilter` with drop-in `is_high_quality`, `filter_flags`, `filter_batch`, `__call__`, and `filter_stats()`.

---

## [2.0.1] - 2026-12-08

Patch release for the `2.0.x` line closing the remaining CubeCL FP16 subnormal stochastic rounding parity gap and updating `serde_json` to `1.0.157`. Public signatures, defaults, and `LuminaV.MATH_VERSION` (`2.0.0`) remain unchanged.

### Fixed
- **CubeCL FP16 Subnormal Stochastic Rounding Parity (`optimizer/crates/luminav-cubecl/src/kernels/math.rs`, `optimizer/crates/luminav-cubecl/src/lib.rs`)**: Replaced the flush-to-zero branch for `exp_f32 < 103` in `quantize_fp16_weyl_cube` with unbiased stochastic rounding over $(0, 2^{-24})$ toward the minimum FP16 subnormal (`0x3380_0000`) when $\lvert x \rvert > \mathrm{rand24} \cdot 2^{-48}$, matching `luminav-core` and the other six FP16 stochastic-rounding backends (AVX2, AVX-512, NEON, Triton JIT, PyTorch eager, and NumPy). Added a bit-exact parity test covering signed zeros, $(0, 2^{-24})$ values, $\pm 2^{-24}$, and $1.5 \cdot 2^{-24}$ against `stochastic_round_fp16_weyl`.

### Security
- **Rust Dependency Update (`Cargo.toml`, `Cargo.lock`)**: Updated `serde_json` from `1.0.154` to `1.0.157` to address `RUSTSEC-2026-0649` and `RUSTSEC-2026-0650` (affected `luminamoon` versions `< 2.0.1`, patched in `2.0.1`).

---

## [2.0.0] - 2026-12-04

General Availability release of **Loomy 2 (`luminamoon` `v2.0.0`)**, stabilizing the public `2.0` API surface across `LuminaV`, `AutoTune`, `luminamoon.nn` (Ra-Family), `luminamoon.data` (`DataPipeline`), and `luminamoon.cli`.

### Added
- **PyPI & Hugging Face Distribution Link Rewriting (`tools/build_universal_wheel.py`, `tools/build_wheel.py`, `tools/sync_huggingface.py`, `.github/workflows/ci.yml`)**: Automatically rewrites relative Markdown and HTML `<a href>` links in PyPI wheel/sdist `METADATA`/`PKG-INFO` to absolute GitHub `blob/main` / `tree/main` URLs (stripping unrendered Mermaid blocks) and rewrites relative Markdown and HTML links across staged Hugging Face Markdown files to absolute Hugging Face `blob/main` / `tree/main` URLs.
- **DeepSpeed ZeRO Guidance (`docs/en/02_user_guide.md`, `docs/faq/technical/README.md`)**: Documented `zero_allow_untested_optimizer` and `zero_force_ds_cpu_optimizer` configuration flags for running `LuminaV` under DeepSpeed ZeRO.

### Fixed
- **Zero-Collective FSDP2 `DTensor` Shard Offsets & `in_backward` Deadlock Fix (`python/luminamoon/optimizer/backends/{fsdp,gpu}.py`, `python/luminamoon/optimizer/in_backward.py`)**: Replaced `torch.distributed.all_gather` in `DTensor` shard element offset calculation with a local analytic formula (exact across 1D/2D/uneven/HSDP meshes with zero NCCL collectives) and prevented per-parameter backward hooks from invoking collectives during FSDP2 `foreach_reduce`.
- **FFI, Memory Safety & Security Fixes (`optimizer/src/python_ffi/{extract,cubecl_ffi}.rs`, `data/src/py_bridge/text.rs`, `optimizer/crates/luminav-triton-aot/src/lib.rs`, `tools/security_audit.py`, `tools/build_universal_wheel.py`, `.github/workflows/`)**:
  * Enforced concrete `torch.Tensor` / `numpy.ndarray` verification, Linux `/proc/self/maps` and macOS `mach_vm_region` writable-page checks, Arrow `RawArrowSchema` null-pointer checks, finite/positive CubeCL scalar validation, and AOT artifact root/prefix rejection.
  * Chunked OSV `querybatch` requests in `tools/security_audit.py` with fail-closed batch length checks, added `os.fsync()` before `os.replace()` in `pin_hash.py`, excluded key/secret artifacts from universal wheels, and added `release/*` workflow triggers and multithreaded `abi3t` smoke checks.
- **Numerical, Optimizer, NN, & `AutoTune` Edge Cases (`python/luminamoon/{optimizer,nn,data,experimental}/`, `eval/modules/v_eval_stats.py`)**:
  * Guarded `ra_softmax` inactive-slot `Inf`/`NaN` backward gradients, `RaNorm` `1e38` BF16 overflow, `pos_ra_gate` / `ra_swiglu` `±Inf` saturation, and NaN-preserving Triton FP16 clamps.
  * Fixed `LuminaV` empty-group torch-mode detection, step-counter rollback on failed dispatch, gradient `numel` mismatch validation, non-contiguous CPU `execution="eager"` routing, duplicate NumPy param-group rejection, and NumPy `load_state_dict` dtype reconciliation.
  * Fixed `AutoTune` `grad` dtype preservation, stateful dataset/sampler restoration, `functools.partial(LuminaV)` unwrapping, `variance_type` preservation in `search_space`, and empty-dataset contract errors.
  * Added `threading.Lock` pickle/`deepcopy` support across `QRoPE`, `DistanceDecayBias`, `LatentKVAttention`, and `OrthogonalHub` (preserving `TwoTierMemory` pickle/`deepcopy` safety transitively), `ReversibleDKDBlock` + `RaMoE(loss_free_balance=True)` bias sync, zero-numel guards in `hadamard.py`/`_t2_l1_step.py`, FP32 state preservation in `Spectral`, and finite-metric gating in `v_eval_stats.py`.
- **Lazy Namespace, CLI & Docs UX (`python/luminamoon/{__init__,_migration_hints,cli,_cli_sections,_cli_backends}.py`, `docs/`)**: Eliminated eager `torch`/`numpy` imports on unknown top-level attribute lookups, aligned CLI help/docs with all `AutoTune` Mode 2 parameters and `DataPipeline` signatures, fixed `--version --output` and conflicting flag handling, and added responsive wrapping and `:focus-visible` styles in MkDocs CSS.

### Internal Verification Note
- **NVIDIA L4 (`sm_89`, CUDA 13.0, PyTorch 2.14.1, Triton 3.8.0)**:
  * Default Linux wheel (`default = []`) built without errors (`manylinux_2_35_x86_64`), `cargo test -p luminav-triton-aot --release` passed (`13/13`, including live `sm_89` `.cubin` parity against the scalar oracle and 182 ELF64 SHA-256 checks), and the Linux `/proc/self/maps` read-only `mmap` guard passed.
  * Native BF16 Tensor Core checks passed across all 12 `LuminaV` Triton-vs-eager combinations (`2`/`1`/`t1`/`t2` x `fp32`/`bf16`/`fp16`, within 1 ULP IEEE-754), BF16 stochastic rounding, `RaNorm`/`RaGELU`/`RaAttention`/`QRoPE`/`RaMoE`/`LinearCrossEntropy`, CUDA Graph replay, and `torch.compile(fullgraph=True)`.
  * Live `--features cubecl-cuda` wheel verified `cubecl_backend="cuda"` on `NVIDIA L4` with `max_diff = 1e-7` across `2`/`1`/`t1`/`t2` vs scalar.
  * Single-run `Qwen/Qwen3-0.6B` (`596.05M` params, BF16, `batch_size=2`, `seq_len=256`, 512 tokens/step) head-to-head on L4: `AdamW(fused=True) + AMP` (`234.03 ms/step`, `73.93 ms` opt, `10,017.2 MB`) vs `LuminaV(t1, none)` (`178.21 ms/step`, `36.51 ms` opt, `4,193.0 MB`), `LuminaV(t2, none)` (`193.86 ms/step`, `48.59 ms` opt, `5,325.9 MB`), `LuminaV(t2, semi)` (`210.10 ms/step`, `65.31 ms` opt, `7,602.1 MB`), and `LuminaV(t1, full)` (`206.70 ms/step`, `64.13 ms` opt, `7,594.7 MB`).
- **2x NVIDIA Tesla T4 (`sm_75`, CUDA 13.0, PyTorch 2.11.0, DeepSpeed 0.20.2)**:
  * All NCCL distributed stages passed: DDP FP16 SR (`0` bit mismatches across ranks for `2`/`1`/`t1`/`t2`), DDP `fsdp_sync=True` warning and `attach_in_backward`, FSDP1 (`FULL_SHARD` and `SHARD_GRAD_OP` + `state_dict` reload), FSDP2 (`fully_shard`/`DTensor` vs 1-GPU parity, `attach_in_backward`), HSDP 2D mesh, GPU `AutoTune` (`restore_diff = 0.0`), `644/644` existing GPU `pytest` tests + `11/11` v2.0 regression checks, and `python -m eval` / `v_eval_suite.py --verify-architecture`.
  * DeepSpeed ZeRO Stage 1, 2, and 3 passed on `Qwen/Qwen3-0.6B` (`596.05M` params, FP16, `batch_size=2`/GPU, global batch `4`, `seq_len=256`, 1,024 tokens/step): ZeRO-2 `ds_step` `276.83 ms` (`AdamW`, `7,267.7 MB`) vs `258.16 ms` (`LuminaV t1`, `6,121.6 MB`) and `268.69 ms` (`LuminaV 2`, `7,258.5 MB`); ZeRO-3 `ds_step` `130.59 ms` (`AdamW`, `9,068.3 MB`) vs `112.09 ms` (`LuminaV t1`, `7,921.3 MB`) and `122.41 ms` (`LuminaV 2`, `9,058.2 MB`). ZeRO-2 CPU Offload hit the 180s container timeout and is not recommended over GPU ZeRO 1–3 or FSDP2.
  * Single-run `Qwen/Qwen3-0.6B` (`596.05M` params, DDP FP16, `batch_size=2`/GPU, global batch `4`, `seq_len=256`, 1,024 tokens/step) head-to-head on 2x T4: `AdamW(fused=True) + AMP` (`836.66 ms/step`, `109.19 ms` opt, `12,730.1 MB`) vs `LuminaV(t1, none)` (`468.25 ms/step`, `45.89 ms` opt, `5,768.9 MB`), `LuminaV(t2, none)` (`482.80 ms/step`, `61.56 ms` opt, `6,911.7 MB`), `LuminaV(t2, semi)` (`485.51 ms/step`, `65.54 ms` opt, `9,188.0 MB`), and `LuminaV(t2, full)` (`505.96 ms/step`, `87.70 ms` opt, `11,473.6 MB`).
- Hardware scope note: physically verified on `sm_75` (2x T4) and `sm_89` (L4); `sm_80` (A100) and `sm_100` (Blackwell) artifacts are verified by ELF64/SHA-256 manifest and unit tests only. These internal checks are single-run verifications rather than full multi-seed LSE-Methodology benchmarks.

---

## [2.0.0rc3] - 2026-12-03

### Added
- **Causal Label Alignment Controls & `HashPinFilter` (`python/luminamoon/data/{packing,_label_ops,pin_hash,loader,_loader_ops}.py`)**:
  * Added `shift_labels: bool = True` to `DataPipeline` and `SequencePacker`, `labels_shifted` / `ignore_index` metadata and `as_hf_inputs()` on `TokenBatch` (preserving packed document-boundary label masking without double-shifting inside Hugging Face `AutoModelForCausalLM`), and `verify_causal_label_alignment()` as a step-0 alignment check.
  * Added thread-safe `HashPinFilter` (`mode="record"` and `HashPinFilter.load(...)` for `mode="replay"`) backed by 128-bit `StreamDeduplicator.compute_hash_128` (`XXH3-128` via Rust or `BLAKE2b-128` in pure-Python fallback), writing 16-byte-per-document `LMPN` manifests via `os.replace` with `exclude_path`/`exclude_hashes`, `missing_count` drift tracking, and deferred `DataPipeline` commit synchronization across `prefetch_batches > 0`, `drop_last=True`, and checkpoint/resume.
- **Per-Token Cross-Attention Readout & Continuation Masking in `CausalMemoryTap` (`python/luminamoon/nn/memory.py`)**: Extended `CausalMemoryTap` with per-token cross-attention readout over past memory chunks and continuation-aware masking for lane-locked long-context training.
- **Per-Batch 2D `(B, S)` `position_ids` in `QRoPE` (`python/luminamoon/nn/{position,_simd_ops,kernels/position}.py`)**: Extended `QRoPE.forward()` and `QRoPE.apply_qk()` to accept 2D `(B, S)` (and broadcast `(1, S)`) integer position tensors such as `TokenBatch.position_ids`, and extended `qrope()` to accept per-batch `(B, S, Q)` (and `(B, 1, S, Q)`) trig tables across PyTorch eager, CPU Rust SIMD, and fused Triton kernels (`stride_trig_b`).
- **Lane-Locked `continue` Packing & Per-Token `loss_mask` (`python/luminamoon/data/{packing,_packing_ops,loader,_loader_ops}.py`)**: Added the `"continue"` packing mode (`SequencePacker(..., mode="continue")` and `DataPipeline(..., packing="continue")`) to keep long-document chunks on the same batch row across steps, emitting `TokenBatch.is_continuation` and supporting `overlap`, `position_mode` (`"global"` or `"chunk_local"`), `cont_token_id`, and `carry_boundary_label`. Also added per-token `loss_mask` support in `SequencePacker.add_document()` and `DataPipeline` for multi-turn SFT and agentic trajectories.
- **Documentation & Interactive Guides (`docs/faq/README.md`, `docs/nn/architecture.md`, `SECURITY.md`, `docs/updates_and_security/README.md`, `mkdocs.yml`)**:
  * Added the Q&A (FAQ) page (`docs/faq/README.md`) and redesigned the interactive architecture and training explorer (`docs/nn/architecture.md`).
  * Documented the `2.x` release support and EOL lifecycle (including the 6-month security-only Python 3.10 bridge for `2.1.x` after `2.2.0` and future major transition windows) alongside patch vs. `.postN` versioning rules across SemVer and PEP 440, added a maintainer `release/2.x` backport workflow, and registered the guide under `Resources -> Verification & Security` in MkDocs.
- **`DynamicRaTanh` Layer & Opt-In `v_reset_interval` (`python/luminamoon/nn/dynamic_tanh.py`, `python/luminamoon/experimental/optimizer/{t2_l1,kernels}.py`)**:
  * Added norm-free `DynamicRaTanh` ($y = \gamma \odot \mathrm{RaTanh}(\alpha x + s, b) + \beta$, exported from `luminamoon.nn` and lazily from `luminamoon`) with learnable scalar `alpha`, optional learnable scalar `shift`, optional elementwise affine parameters, PyTorch autograd, and NumPy parity.
  * Added opt-in periodic second-moment reset (`v_reset_interval`, default `None`) to `LuminaVL1Experimental` for non-FP32 quantized state modes, clearing second-moment $s$ and resetting its local bias-correction counter `s_step` to `1` every `v_reset_interval` steps while preserving first-moment $m$ across eager paths, fused Triton kernels, and `state_dict`/`load_state_dict`.
- **Opt-In `RaMoE` Dynamic Bias & `ra_sigmoid` Routing (`python/luminamoon/nn/{moe,_moe_ops}.py`)**: Added auxiliary-loss-free dynamic expert bias (`loss_free_balance=True`, default `False`; `bias_update_speed=1e-3`, `update_expert_bias()`), rational sigmoid gating (`router_gate="ra_sigmoid"`), and configurable `shared_expert_hidden_features` across PyTorch and NumPy paths while keeping default `RaMoE` routing and `state_dict` keys unchanged.
- **FineWeb Heuristics & ASCII Fast-Path in `QualityFilter` (`data/src/quality.rs`, `python/luminamoon/data/`)**: Added opt-in FineWeb line-level thresholds (preset defaults: `min_punct_line_ratio=0.12`, `max_dup_line_char_ratio=0.10`, `max_short_line_ratio=0.67`), `QualityFilter.for_fineweb()`, `fineweb_heuristics=True`, `DataPipeline(..., quality="fineweb")`, and Rust `passes_quality_fast` short-circuiting with `is_ascii()` fast-paths, with matching line heuristics and short-circuiting in the pure-Python fallback.
- **SIMD Kernels for CPU `luminamoon.nn` (`optimizer/crates/luminav-simd/`)**:
  * Added AArch64 NEON forward and backward kernels for `RaNorm`, `RaTanh`, `RaSwiGLU`, `RaGLU`, and `ra_softmax` (in-place and out-of-place) in `neon/ra.rs` and `ra_softmax/neon.rs`, wired into runtime CPU dispatch alongside existing x86_64 AVX2 (and `ra_softmax` AVX-512) paths.
  * Added x86_64 AVX2+FMA and AArch64 NEON SIMD kernels for `qrope_batch_f32` (`qrope.rs`) with scalar tail fallback and parity tests.

### Changed
- **GQA-Grouped LPT CTA Swizzle in Triton `RaAttention` (`python/luminamoon/nn/kernels/{_attn_schedule,attention_fwd,attention_bwd}.py`)**: Added a 2D CTA swizzle (`_swizzle_gqa_lpt_pid`) combining longest-processing-time (LPT) causal tile order with GQA head grouping (`SWIZZLE_TILES=4`) across forward, `dQ`, and `dK/dV` Triton kernels to improve L2 cache reuse of shared K/V tiles and per-head Q/dO tiles.
- **Experimental FP16 & Tensor Core Paths (`python/luminamoon/experimental/`)**:
  * Enabled `torch.float16` support (with unbiased FP16 stochastic rounding, $\pm 65504$ overflow clamping, and branchless weight decay for `sm_75` Triton MLIR compatibility) across all three fused Triton kernels (`fp8_packed16`, `mix_fp8_fp4`, `fp4_packed8`), fused buckets, and the eager fallback in `LuminaVL1Experimental`.
  * Added E8M0 power-of-two Tensor Core autograd paths (`_ScaleResilientLinearFP16Fn`, `_ScaleResilientConv2dFP16Fn`) for `PrecisionWrapper(mode="fp16_e8m0")` that avoid per-layer FP32 copies of FP16 inputs and weights, removed per-layer host `.item()` synchronizations in `ScaleResilientLinear._compute_smooth_scale`, used `torch.float8_e4m3fn` casting in `quantize_e8m0_tensor` for deterministic FP8 quantization, and routed CUDA BF16 low-bit GEMMs through BF16 Tensor Cores.
- **CI Action Pinning & Layout Cleanup (`.github/workflows/`, `docs/`, `tests/`, `eval/`, `benchmarks/`)**:
  * Pinned GitHub Actions across workflow files to full commit SHAs.
  * Normalized test, eval, and benchmark module filenames, aligned CLI help and API documentation with current exports, and organized experimental modules under dedicated helpers.
  * Configured `GLOO_SOCKET_IFNAME=lo0` on macOS (`darwin`) and consolidated repeated `torch.multiprocessing.spawn` calls in `tests/test_optimizer_fsdp.py` while keeping all FSDP1, empty-shard, FSDP2/DTensor, and HSDP-2D test cases intact.

### Deprecated
- **Python 3.10 Runtime Support (`python/luminamoon/__init__.py`)**: Added a `DeprecationWarning` on import under Python `< 3.11` (suppressible via `LUMINAMOON_SUPPRESS_WARNINGS=1`). Python 3.10 remains supported through `2.0.x` and `2.1.x`, with support scheduled to end in `2.2.0`.

### Fixed
- **Plain-Tensor `fsdp_sync=True` Guard & Overview Sidebar (`python/luminamoon/optimizer/`, `tools/prepare_mkdocs.py`, `README.md`, `docs/`)**: Added a one-time `UserWarning` (`warn_plain_tensor_fsdp_sync`) when `fsdp_sync=True` is enabled on parameter groups containing plain (non-`DTensor`, non-`FlatParameter`) tensors across multiple ranks (guiding replicated DDP users to leave `fsdp_sync=False`), gated `fsdp_sync` checks in standalone NumPy mode, honored `warn=False` in `attach_in_backward()`, and restored the left navigation sidebar on the MkDocs `overview.md` page.
- **FFI Read-Only Guards, Shared Cache Synchronization & Pre-RC3 Edge Cases (`optimizer/src/`, `python/luminamoon/{nn,optimizer,data,experimental}/`)**: Guarded read-only buffers and inference-mode tensors across Rust FFI boundaries, synchronized shared runtime caches for free-threaded Python (`3.14t`/`3.15t`), and resolved edge cases across `QRoPE`, `DynamicRaTanh`, `_as_numpy`, `v_reset_interval`, `LatentKVAttention` static cache, `ScaleResilientLinear` extreme scales and weight tying, and `DataPipeline` resume state.
- **Experimental Static Typing (`python/luminamoon/experimental/`)**: Resolved Pyright diagnostics when `torch` is installed by adding buffer annotations in `TMac2BitLinear` (`tmac.py`), importing `conv2d_input`/`conv2d_weight` from `torch.nn.grad` in `_precision_autograd.py` with `nn.Parameter` casts in `precision_wrapper.py`, adding `# type: ignore` comments for Triton stubs in `kernels.py` and `Optimizer.step` overrides in `spectral.py` and `t2_l1.py`, and replacing direct `torch._foreach_copy_` access with a `getattr` lookup and copy-loop fallback in `_t2_l1_step.py`.
- **Draft Release Body Sync (`.github/workflows/ci.yml`)**: Updated the `draft-release` workflow job to include an opening note and GitHub-generated PR notes in `RELEASE_NOTES.md`, disable duplicate auto-appending, and patch existing draft release bodies on re-tag without modifying published releases.

### Internal Verification Note
- On an NVIDIA L4 GPU (`sm_89`, CUDA 13.0, PyTorch 2.14.1, Triton 3.8.0, wheel built from `07c47e8` with `--features experimental,cubecl-cuda` / `cubecl 0.11.4`), the initial source-checkout `pytest tests/` run reported `613 passed, 15 skipped, 1 failed` (`test_inference_mode_tensor_rejected_by_rust_ffi` failed under `PYTHONPATH` source shadowing), while the targeted installed-wheel re-run passed (`93 passed, 1 skipped`, including that test), live `LuminaV(execution="cubecl")` checks passed on host PyTorch/NumPy buffers, and single-run training checks ran with zero NaN/Inf and decreasing loss on `SmolLM2-135M` + `WikiText-2` BF16 (`val_loss` `14.65 -> 5.80`, `9,768 tok/s`, `2,941 MiB`) and `Ra-ResNet18` + `CIFAR-10` BF16 (5 epochs, `val_acc` `9.94% -> 83.53%`, `2,288 img/s`), alongside single-run checks of `PrecisionWrapper(w8a8g8)` + `LuminaVL1Experimental`.
- On 2x NVIDIA T4 GPUs (`sm_75`, CUDA 13.0, PyTorch 2.11.0, Triton 3.6.0, commit `07c47e8`), 7/7 NCCL multi-GPU stages (`FSDP2`, `DDP`, `attach_in_backward()`, Hugging Face `accelerate`, `CausalMemoryTap`), FP16 comparison runs, and a 10,000-step `torch.compile` + NCCL DDP stability run on WikiText-2 (46.7M Ra-Transformer, 40.96M tokens, `~22,717 tok/s` average / `~27,160 tok/s` final window, `1,857 MiB`, `0 NaN/Inf`, `max_weight_diff = 2.38e-7`, `train_loss` `6.83 -> 0.3416` from step 1,000, `val_loss` `11.06 -> 14.65` with multi-epoch overfitting) completed without runtime errors.
- On 2x NVIDIA T4 GPUs (commit `403cf97`), a 10,000-step bilingual Wikipedia (`20231101.en` + `20231101.id`) `ReversibleDKDStack` + hybrid `RaMoE` run (59.79M params, 40.96M tokens, `~21,732 tok/s`, `2,503 MiB`, `0 NaN/Inf`, `val_en_loss` `11.20 -> 5.51`, `val_id_loss` `11.20 -> 3.00`, `max_weight_diff = 4.77e-7`, step-5000 reload with identical greedy generation, and stateless FP16 SR determinism probes showing `0` bit mismatches across ranks with `fsdp_sync=False`) completed all 10,000 steps; its post-loop FP16 `LatentKVAttention` KV-cache logit-parity assertion exceeded the `5e-2` threshold (`max_kv_cache_logit_diff = 0.3203` at step 2,500, `0.1680` at step 5,000, `0.0156` at step 10,000, while `kv_cache_greedy_parity` stayed `True` at steps 2,500, 5,000, and 10,000).
- These are single-run internal verification checks rather than full multi-seed LSE-Methodology benchmarks.

---

## [2.0.0rc2] - 2026-12-01

### Added
- **Opt-In In-Backward Parameter Stepping (`python/luminamoon/optimizer/in_backward.py`)**: Added `InBackwardController`, `attach_in_backward()`, and `LuminaV.attach_in_backward()` using PyTorch >= 2.1 `Tensor.register_post_accumulate_grad_hook` callbacks to update each trainable leaf parameter during `loss.backward()`, release `param.grad` immediately when `clear_grad=True`, support gradient accumulation via `accumulate()`, and synchronize PyTorch LR schedulers via `finish_step()` while keeping `MATH_VERSION = "2.0.0"` unchanged.
- **Mandatory Triton AOT SHA-256 Verification (`optimizer/crates/luminav-triton-aot/src/sha256.rs`)**: Added SHA-256 digests for all 182 manifest-indexed `.cubin`/`.hsaco` binaries and fail-closed verification (`ArtifactChecksumMissing`, `ArtifactChecksumMismatch`) checked before synthetic-stub detection and propagated under `ExecutionMode::Auto`.
- **Opt-In Experimental Low-Bit Modules (`python/luminamoon/experimental/`, `optimizer/crates/luminav-experimental/`)**: Added `LuminaVL1Experimental` (`fp8_packed16`, `mix_fp8_fp4`, `fp4_packed8`), `PrecisionWrapper` with `mode="auto"` routing (`detect_lowbit_capabilities`), `HadamardRaNorm`, `triton_h16_transform`, and optional Rust experimental FFI (`--features experimental`).

### Fixed
- **Core Math, PRNG, SIMD & CubeCL Parity**: Fixed infinity-norm rescaling in `apply_rpm_pair`, sign-comparison CWD underflow, `f64` fallback for overflowing `p_sq_sum` in radial bounds, NaN propagation in `apply_rational_bound`, `derive_weyl_step_offsets(0)` step clamping, unbiased FP16 stochastic rounding below $2^{-24}$, overflow-safe `ra_norm_bwd`, and `±inf` guards in `luminav-cubecl` neural kernels.
- **Core NN, Optimizer & Data Pipeline Fixes**: Fixed `_ptr_aligned` bitmask keying, `restore_value=["z_ptr"]` on in-place CE chunk backward, FP16 `LinearCrossEntropy` chunk-0 overflow and shifted `label_smoothing > 0` sums, `ReversibleDKDBlock` `None` output grads, `LatentKVAttention` masks and thread-safe caches compatible with `torch.compile`, `±inf` handling and NumPy `float32` dtype preservation in `ra_tanh`/`ra_gelu`/`pos_ra_gate`, `NaN` lane masking in `ra_softmax`, FSDP `None`-grad rank sync (`sync_fsdp_grad_presence`) and world-size-invariant SR shard offsets, tied-weight bucket aliasing detection, `concat_straddle` exact-once resume across batch boundaries, `DualMetadataManager` rollback persistence and `open_coordinate_only`, `StreamDeduplicator.load_wal` hash retention, and `native_fp8_supported()` string device normalization plus torch-less lazy import safety in `luminamoon.experimental._capabilities`.
- **Rust Soundness, Driver Safety, Wheel Privacy & Docs**: Replaced unsafe UTF-8 assumptions in `StringView16` with checked `[u8; 12]` slicing, restricted Windows CUDA/HIP DLL loading to trusted system paths (`LOAD_LIBRARY_SEARCH_SYSTEM32` / resolved `%HIP_PATH%\bin`), added stream synchronization and RDNA 4 (`gfx120x`) arch guards in `HipDriver`, added CUDA primary context binding/release and module unload in `CudaDriver` plus alignment/aliasing/null checks in `luminav-triton-aot` C-API host buffers, switched release profile to `panic = "unwind"` for PyO3 safety, scoped `tools/build_wheel.py` metadata scrubbing to `.dist-info/` with fail-closed cleanup, standardized `Lumina Moon` naming, and updated `references/README.md` and `references/bibliography.bib` with primary-source citations.
  * *Internal Verification Note*: On a single NVIDIA L4 GPU (`sm_89`, CUDA 13.0, PyTorch 2.14, Triton 3.8), 514/514 non-CubeCL GPU tests passed, and single-run internal training checks converged with zero NaN/Inf on `SmolLM2-135M` + `WikiText-2` (60 steps, BF16, `LuminaV` `t2` Triton + `RaNorm` + `LinearCrossEntropy`, `val_loss` `14.65 -> 5.80`, ~2.94 GiB peak VRAM) and `Ra-ResNet18` + `CIFAR-10` (5 epochs, `val_acc` `9.94% -> 83.40%`, ~1.27 GiB peak VRAM), alongside `PrecisionWrapper(w8a8g8)` + `LuminaVL1Experimental`. In additional 2x NVIDIA T4 (`sm_75`, CUDA 13.0, PyTorch 2.11, Triton 3.6) internal checks (`maturin --features experimental`), 2-rank NCCL `FSDP2` (`fully_shard`, `loss` `0.9252 -> 0.1684`, `ema_max_diff = 0.0`, `none_grad_ema_diff = 0.0`, 2-GPU vs 1-GPU FP16 SR bit-exact `0.0`), 2-rank `DDP` (`max_weight_diff = 1.49e-8`), `attach_in_backward()` (single-GPU `8.85e-8` parity and 2-rank `FSDP2` `loss` `0.9252 -> 0.2824`, `ema_max_diff = 0.0`), and Hugging Face `accelerate 1.15.0` (`DDP` and `FSDP`, FP16) all passed. In T4 FP16 comparison runs (zero NaN/Inf across all paths), `SmolLM2-135M` (35 steps) reached `loss` `3.173` (`2,897 MiB`, `2,774 tok/s`) with `GradScaler`, `3.308` (`1,758 MiB`, `3,133 tok/s`) in pure FP16 `master_weights="none"` + SR, and `3.181` (`2,506 MiB`, `568 tok/s`) with experimental `PrecisionWrapper(fp16_e8m0)` + `LuminaVL1Experimental(mix_fp8_fp4)` without `GradScaler`; `Ra-ResNet18` + `CIFAR-10` (2 epochs) reached `75.44%`, `75.28%`, and `74.68%` validation accuracy across the same three paths (`1,043` / `954` / `1,664 MiB`). These are single-run internal verification checks rather than full multi-seed LSE-Methodology benchmarks.

---

## [2.0.0rc1] - 2026-11-24

### Added
- **`DataPipeline`, `TokenBatch`, and `SequencePacker` (`python/luminamoon/data/{loader,_sources,packing}.py`)**: Added a streaming data pipeline supporting multi-source mixing, rank/worker sharding, cleaning, quality filtering, exact/MinHash deduplication, PII masking, custom `filter_fn`, document-isolated sequence packing (`best_fit`, `concat`, `pad`), resumable checkpointing (`commit()`, `state_dict()`, `load_state_dict()`), and multi-epoch iteration (`reset()`, `set_epoch()`).
- **Interactive CLI & In-Python Help (`python/luminamoon/cli.py`)**: Added the `luminamoon` console script (`luminamoon --help`, `--topic`, `--output`, `--quiet`, `--no-hardware`, `--version`) and `luminamoon.help()` / `LuminaV.help()` reference helpers.
- **CubeCL GPU Backend (`optimizer/crates/luminav-cubecl`)**: Replaced the legacy `ash` Vulkan crate with an optional CubeCL GPU backend (`wgpu`, `vulkan`, `metal`, `cuda`, `hip`, `cpu` features) supporting all four `LuminaV` buffer modes (`2`, `1`, `"T1"`, `"T2"`) and `luminamoon.nn` ops (`is_cubecl_available()`).
- **LuminaV v2.0.0 Optimizer Controls & FSDP2 Support**: Added Cautious Weight Decay (`cautious_weight_decay=False`), Rational-Tempered Variance (`variance_type="rtv"`, `variance_temper=3.0`), opt-in Rotational Pre-Conditioned Momentum (`momentum_type="standard" | "rpm"`, default `"standard"`, pairwise Cayley rotation across all 4 buffers on PyTorch eager, Triton JIT, CubeCL, Rust SIMD, Scalar, and NumPy backends—precompiled Triton AOT binaries target `momentum_type="standard"`—with Z3 SMT checks in `tests/test_rpm_v2.py`), configurable coordinate bound floor (`bound_floor=1e-2`), and PyTorch `FSDP2` / `DTensor` / `HSDP` rank sync alongside FSDP1 and DDP.
- **Triton `doc_ids` Block-Sparse Attention & Fused Vision Kernels (`python/luminamoon/nn/`)**: Added `doc_ids: Optional[Tensor] = None` document isolation with block-sparse tile skipping and a fast path for non-differentiable `attn_mask` to `RaAttention` / `ra_attention` (`tests/test_nn_doc_ids_v2.py`), plus fused Triton CUDA forward/backward kernels for `RaGELU` and `RaBatchNorm2d` in `python/luminamoon/nn/kernels/vision_act.py` (`tests/test_nn_vision_triton_v2.py`).
  * *Internal Test Note*: During internal development tests on an NVIDIA L4 GPU (no public benchmarks are published yet), passing `doc_ids` directly to Triton `RaAttention` increased packed-LM throughput from ~13.9K tok/s (dense mask) to ~49.9K tok/s eager and ~70.4K tok/s with `torch.compile` (~1.03 GiB VRAM), block-sparse `doc_ids` tile skipping reduced packed attention latency by ~2.0x–2.3x, and fused Triton `RaBatchNorm2d` / `RaGELU` improved ResNet-34 128x128 throughput from ~293 img/s (9.44 GiB) to ~2,020 img/s (1.22 GiB). In separate internal ablations under `buffer="t1"`, opt-in `momentum_type="rpm"` gave lower validation perplexity on SmolLM2-135M and higher Top-1 accuracy on ConvNeXt-Tiny and pure-BF16 ViT-Base/16 than `momentum_type="standard"` with no extra optimizer memory.
- **Position, Latent Attention, Reversible Drift-Kick-Drift (DKD) Blocks, and Memory Modules (`python/luminamoon/nn/`)**:
  * **Position (`position.py`, `kernels/position.py`)**: Added `QRoPE` / `qrope` (Double-Quaternion Rotary Position Embedding via $\mathrm{Spin}(4)$ on 4-element head blocks with fused Triton CUDA forward/backward kernels), `DistanceDecayBias` (linear and rational per-head distance decay with optional prefix hub damping), and `Sinusoidal3DEmbedding`.
  * **Latent & Slot Attention (`attention.py`, `_latent_attention.py`, `_attention_dispatch.py`, `_attention_bias_ops.py`, `_custom_ops_bias.py`)**: Added `LatentKVAttention` (low-rank Key-Value latent projection with `cache_mode="latent"` or `"kv"`, GPU shared-memory SRAM-fused non-learnable distance decay and hub causal masking in Triton `Flash-RaAttention` via `torch.library.custom_op` and compiled CUDA `flex_attention`), `SlotCrossAttention` (with Feature-wise Linear Modulation / FiLM), and thread-safe `use_attention_backend` / `get_attention_backend` context helpers (`"auto"`, `"sdpa"` = Scaled Dot-Product Attention, `"ra"`, `"flash"`, `"cudnn"`, `"fa3"`, `"flex"`).
  * **Reversible Blocks (`blocks.py`, `_reversible_ops.py`)**: Added `ReversibleDKDBlock`, `ReversibleDKDStack`, `resolve_selective_reversible`, and `ResidualRollout`, supporting selective reversibility (`"none"`, `"all"`, `"every"`, `"even"`, `"odd"`, `"first_half"`, `"second_half"`, `"indices"`), custom `kick_attn_fn` / `drift_ffn_fn` factories, per-block or whole-stack `torch.compile` (keeping `state_dict` keys unchanged), and CUDA Graph boundary guards for modes such as `mode="reduce-overhead"`.
  * **Memory & Hub (`memory.py`)**: Added `OrthogonalHub` ($\mathrm{SO}(H)$ float32 Cayley prefix hub with eval caching), `DirectiveGate` (chunk cosine/FiLM gating), `TwoTierMemory` (two-tier slot memory combining Tier-1 `L1` leading slots and Tier-2 `L2` multi-head token-max LogSumExp selector with `encode_keys(...)` / `cached_keys` reuse), `CausalMemoryTap`, and `assert_causal_no_leak` (with batch-invariant `RaMoE` dispatch during leak checks).
- **Two-Mode `AutoTune` & Checkpoint Metadata (`python/luminamoon/optimizer/{autotune,_model_profile,_lr_probe}.py`)**: Added standalone `luminamoon.optimizer.AutoTune` (`LuminaV(..., tuning=tune)`) combining architecture, precision, and VRAM starting hyperparameters with an optional `loss_fn` LR and gradient-spike probe that restores parameters, module buffers, gradients, training mode, and RNG states unchanged, selective `tune_params`, `for_optimizer()` / `build()` helpers for other PyTorch optimizers (`AdamW`, `SGD`, etc.), and `weights_only=True`-safe settings saved under `state_dict()["luminav_tuning"]`.
- **Runtime `execution="auto"` Benchmarking & CLI Diagnostics (`luminamoon doctor` / `luminamoon setup`)**: Updated `execution="auto"` to benchmark available backends on the first active step (timing only the last few steps to skip warmup), enforced fail-fast `RuntimeError` / `DispatchError::BackendUnavailable` with install instructions for the current OS and PyTorch build when explicit `execution="triton"` or `"cubecl"` is unavailable, and added `luminamoon doctor [--benchmark]` plus opt-in `luminamoon setup <triton|gpu|cubecl> [--dry-run] [--yes]`.
- **Lazy Root Package Loading (`python/luminamoon/__init__.py`)**: Adopted PEP 562 lazy imports (`__getattr__`, `__dir__`, `TYPE_CHECKING`) so `import luminamoon` and `import luminamoon.data` do not eagerly import `luminamoon.optimizer` or `torch`, with migration messages for removed v1 symbols.
- **Direct Sibling Extension Loader (`python/luminamoon/data/_ffi.py`)**: Loads the sibling native extension binary directly without importing `luminamoon.optimizer` or scanning unrelated `sys.path` locations.
- **ARM64 `NEON` SIMD Backend (`optimizer/crates/luminav-simd`)**: Added AArch64 `NEON` vectorized kernels alongside deduplicated x86_64 `AVX-512` and `AVX2` paths.
- **Precompiled Triton AOT GPU Binaries (`optimizer/crates/luminav-triton-aot`)**: Replaced synthetic stubs with 182 compiled ELF64 GPU kernels (14 kernels across 13 CUDA and ROCm architectures), supporting `Dual` (`buffer=2`), `TdClm` (`buffer=1`), `T1`, and `T2`.
- **256-Byte `LMDL v2` Checkpoints, 128-Bit `XXH3-128` WAL & Arrow PyCapsule (`data/src/`)**: Upgraded `StateTracker` to 256-byte dual-slot Ping-Pong checkpoints (with `consumed_tokens` tracking), `StreamDeduplicator` to 128-bit `XXH3-128` hashes with $O(\Delta)$ append-only `LMWL v2` WAL (separated from pure-Python `LMWP v2` BLAKE2b-128 WAL), double-hashed MinHash LSH (adapted from Kirsch-Mitzenmacher), and `StringTensor.__arrow_c_array__` Arrow C-Data Interface export.
- **Tests & CI Coverage**: Added `tests/test_version.py`, `tests/test_root_lazy_and_ffi_v2.py`, `tests/test_autotune_v2.py`, `tests/test_backend_dispatch_v2.py`, `tests/test_rpm_v2.py`, `tests/test_optimizer_{api,parity,fsdp}_v2.py`, `tests/test_nn_{core,attention,loss_moe,compile,precision,doc_ids,vision_triton}_v2.py`, `tests/test_nn_reversible_latent_modules.py`, and `tests/test_data_{core_v2,pipeline_v2,v2_unified,fallbacks_modular}.py`, wired into `.github/workflows/ci.yml` with file line-budget checks.

### Changed
- **Reorganized Python & Rust Layout**:
  * Split `python/luminamoon/optimizer/` into `config.py`, `migration.py`, `buckets.py`, `state.py`, `luminav.py`, and `backends/{eager,fsdp,gpu,numpy_backend,triton/}`.
  * Split `python/luminamoon/nn/triton_kernels.py` into separate kernel files under `python/luminamoon/nn/kernels/`, separated `attention.py` / `loss.py` / `blocks.py` internals into `_attention_ops.py`, `_attention_bias_ops.py`, `_attention_dispatch.py`, `_latent_attention.py`, `_reversible_ops.py`, `_loss_ops.py`, and `_custom_ops{,_bias,_moe}.py`, and moved CLI help section text into `python/luminamoon/_cli_sections.py`.
  * Split `data/src/py_bridge.rs` into `data/src/py_bridge/{mod,state,text,pipeline,wal}.rs`, and organized `python/luminamoon/data/` around `loader.py`, `_loader_ops.py`, `_sources.py`, `packing.py`, `collate.py`, `pipeline.py`, `ring_buffer.py`, `_ring_codec.py`, and `fallbacks/`.
- **Updated v2 Public API**:
  * `LuminaV`: Updated `buffer` (`1`, `2`, `"T1"`, `"T2"`), `execution` (`"auto"`, `"triton"`, `"cubecl"`, `"simd"`, `"eager"`, `"scalar"`), read-only `MATH_VERSION = "2.0.0"` / `get_math_version()`, and `seed` reproducibility.
  * `luminamoon.nn`: Updated exports to `RaNorm`, `RaBatchNorm2d`, `RaTanh`, `RaGELU`, `RaSwiGLU` (`ra_swiglu`), `RaGLU` (`ra_glu`), `pos_ra_gate`, `ra_softmax`, `RaAttention` (`ra_attention`), `LinearCrossEntropy` (`linear_cross_entropy`, with `save_logits`), `RaMoE` (packed 3D weights, grouped GEMM, and optional `router_logit_bound`), and the PyTorch position, latent/slot attention, reversible DKD block, and memory modules (`QRoPE`/`qrope`, `DistanceDecayBias`, `Sinusoidal3DEmbedding`, `LatentKVAttention`, `SlotCrossAttention`, `use_attention_backend`/`get_attention_backend`, `ReversibleDKDBlock`, `ReversibleDKDStack`, `resolve_selective_reversible`, `ResidualRollout`, `OrthogonalHub`, `DirectiveGate`, `TwoTierMemory`, `CausalMemoryTap`, `assert_causal_no_leak`).
  * `luminamoon.data`: Aligned FFI function signatures and defaults across Rust, `_stubs.py`, and `fallbacks/`, added batched tokenization (`tokenizer_batch_size`), configurable `token_dtype` (`"int64"` or `"int32"`), and double-buffered pinned staging to `TokenRingBuffer`, and upgraded Parquet/Arrow serialization to 64-bit `LargeUtf8`/`LargeBinary` with `data = ["pyarrow>=15.0.0", "polars>=1.0.0"]` optional extra.
- **Pre-Release Fixes & Guards (`v2.0.0rc1`)**:
  * Fixed long-document tail loss across `DataPipeline.commit()` + resume, fixed prefetch deduplication / PII-mask ordering and `DataPipeline.close()` shutdown spin, removed orphan `.meta.dedup` file creation, fixed `ResumablePipeline.load_state_dict()` off-by-one cursor handling without `checkpoint_path`, and forwarded `filter_fn` in `DataPipeline.as_collate_fn()`.
  * Added upfront shape, boolean mask, empty/0-D, and FP16 safety guards across `RaNorm`, `ra_attention`, `ra_softmax`, `RaMoE`, and `luminav-cubecl`.
  * Added FFI scratch buffer contiguity checks, byte-range pointer anti-aliasing, thread-local workspace capacity capping, and `DTensor` bucket-fusion guarding.
  * Passed explicit `enable_fp_fusion=True` across all Triton optimizer and `luminamoon.nn` kernel launches and PTX compilation tests for compatibility without deprecation warnings across Triton 3.9 and 3.10+.
  * Updated documentation, reference bibliography entries (`references/bibliography.bib`, `references/README.md`, `eval/LSE_Methodology.pdf`), and MkDocs/GitHub raw-tree links to match the `v2.0.0rc1` API.
  * Updated `tools/sync_version.py` for PEP 440 prerelease/Cargo SemVer syncing (`2.0.0rc1` <-> `2.0.0-rc.1`) and `tools/build_universal_wheel.py` to emit console script `entry_points.txt`.
- **Informational OSV Advisory Handling**: Classified non-security RustSec `unmaintained`/`notice` advisories as non-blocking warnings while still blocking on all CVEs, GHSAs, CVSS scores, and `unsound` advisories.

### Fixed
- **RaAttention Latency (#142)**: Added fused Triton `Flash-RaAttention` forward/backward kernels, `torch.compile`/TorchInductor custom-op wiring, and Rust `AVX-512`/`AVX2` Rayon SIMD CPU paths (with portable scalar Rust fallback on ARM64).
- **Triton `buffer="t2"` Step-1 Scratch Persistence (#149)**: Saved `cautious_scale` and `bound_scale` to `scratch[3..4]` in `_lumina_t2_pass2_kernel` on `program_id(0) == 0`, matching the other buffer modes.
- **`ra_softmax` & `ra_attention` Backward Stability and Gradcheck (#150)**: Factorized backward passes for shift-invariance through $x _ {\max}$ and numerical stability near the compact-support boundary ($\Delta \approx 16$), with `torch.autograd.gradcheck` and `float32`/`bfloat16` boundary tests.
- **`RaAttention` `qk_norm` & `RaNorm` $L_1$ Documentation (#151)**: Documented the `qk_norm=True` recommendation for `RaAttention` when training from scratch and the $L_1$ outlier behavior note for `RaNorm`.
- **Triton `RaNorm` Kernel Cache Key & Pyright Check**: Included `HAS_WEIGHT` and `HAS_BIAS` flags in the `triton_ra_norm` compiled-kernel cache key and fixed a Pyright check on `DistanceDecayBias.forward` when PyTorch is installed.

### Removed
- Removed `optimizer/crates/luminav-vulkan` (replaced by `luminav-cubecl`), dead `optimizer/reference/` monolithic scripts, legacy runtime version setters (`set_version`, `ModularVersionResolver`), `python/luminamoon/data/version.py`, `python/luminamoon/data/adapters.py`, `LumiRingBuffer`, and v1 NN layers/aliases (`PosRaGLU`, `TriGLU`, `RaEMA`, `ra_ema`, and academic aliases).

---

## [1.1.1.post2] - 2026-11-09

### Fixed
- **NN Attention GQA Mixed-Precision**: Enforced automatic dtype alignment (`v_match = v.to(do.dtype)`) across Grouped-Query Attention operations (`_gqa_matmul_do_vt`, `_gqa_matmul_pv`, `_gqa_matmul_qk`, `_gqa_matmul_pt_do`, `_gqa_matmul_ds_k`, `_gqa_matmul_dst_q`), systematically preventing scalar type mismatches (`Float != Half`) during mixed-precision autograd backward passes.
- **NN Attention QK-Norm Casting**: Preserved the input activation tensor precision (`q = q_norm(q).to(x.dtype)`) under AMP autocast, preventing asymmetric FP32 weight promotion on query and key vectors.
- **NN MoE Parameter Alias**: Added `dim` keyword parameter alias to `RationalMoE` and `HybridRationalMoE` (`eff_in = in_features if in_features is not None else dim`) for compatibility with standard transformer block naming conventions.

---

## [1.1.1.post1] - 2026-11-09

### Added
- **Ra-Family Neural Architecture Extensions (`luminamoon.nn`)**:
  * **Fused Linear Cross-Entropy (`FusedLinearCrossEntropy`, `ChunkedLinearCrossEntropy`, `fused_linear_cross_entropy`, `chunked_linear_cross_entropy`)**: Computes output projection $z = (x W^\top + b) \cdot \text{scale}$ and cross-entropy loss across token chunks (`chunk_size=2048` on CUDA, `512` on CPU) with Triton online LogSumExp and in-place analytical backward kernels (`_fused_ce_chunk_fwd_kernel`, `_fused_ce_chunk_bwd_inplace_kernel`, `_fused_linear_ce_fwd_kernel`) without materializing the full $[B \cdot N, V]$ vocabulary logit tensor in memory. Supports both stateful LM-head mode (`in_features`, `vocab_size`) and stateless criterion mode, `label_smoothing`, `logit_scale`, `ignore_index`, and native low-precision (`bfloat16`/`float16`) Tensor Core GEMM.
  * **Rational Mixture of Experts (`RationalMoE`, `HybridRationalMoE`, `RaMoE`, `permute_tokens_by_expert`)**: Top-$k$ sparse Mixture-of-Experts layer using `ra_softmax` router gating (`ra_scale`, `aux_loss_coef`, `return_aux_loss`) paired with `PosRaGLU`, `RaGLU`, or `TriGLU` experts, optional always-active shared experts (`num_shared_experts`), and a contiguous token permutation dispatcher (`torch.argsort` + `index_add_`).
  * **Grouped-Query & Multi-Query Rational Attention (`RaGQA`, `RationalGQA`, `num_kv_heads`)**: Added native GQA/MQA support ($H_q \bmod H _ {\text{kv}} = 0$) in `RaAttention` and `ra_attention` without expanding KV heads in memory when executing the Triton kernel.
  * **TensorCore Dot-Product Triton Kernels for `ra_attention`**: Updated `_flash_ra_attn_fwd_kernel`, `_flash_ra_attn_bwd_dq_kernel`, and `_flash_ra_attn_bwd_dkdv_kernel` to use matrix-multiply tile accumulation (`tl.dot`) for $D \ge 16$ power-of-two head dimensions while retaining scalar fallback for $D < 16$.
  * **Fused Multi-Head Rational EMA (`RaEMA`, `FusedRaEMA`, `RationalEMA`, `ra_ema`, `fused_ra_ema`)**: Added multi-head exponential moving average recurrence $h_t = a_t h _ {t-1} + (1 - a_t) x_t$ with positive rational decay gating (`pos_ra_gate`) and single-launch Triton forward/backward scan kernels (`_fused_ra_ema_fwd_kernel`, `_fused_ra_ema_bwd_kernel`).
- **Asynchronous Token Ring Buffer (`luminamoon.data`)**:
  * **`TokenRingBuffer` / `LumiRingBuffer`**: Added a thread-safe circular token buffer (`push`, `pop_tokens`, `next_batch`, `pop_batch`, `wait_for_prefill`, `close`) backed by contiguous `int64` storage with background producer prefill (`auto_prefill_tokens`) and optional page-locked host memory (`pin_memory=True`) for streaming `(input_ids, labels)` batches (`[batch_size, seq_len]`).
- **Stochastic Rounding for Innovation Variance (`exp_avg_sq`) Across All Backends**:
  * Added independent variance seed derivation (`seed_v = (seed_m + 0x2A6D365B) & 0x7FFFFFFF` via `derive_variance_seed`) alongside `derive_kernel_seeds` and enabled stochastic rounding on low-precision (`bfloat16` / `float16`) innovation variance state updates ($v_t = \beta_2 v _ {t-1} + (1 - \beta_2) d_t^2$) across Triton JIT/AOT kernels, Rust AVX-512/AVX2/Scalar kernels, Vulkan SPIR-V shaders, and PyTorch/NumPy fallbacks. Prevents `bfloat16` round-to-nearest-even stagnation during variance decay when $\beta_2 = 0.999$.

### Changed
- **Default Learning Rate (`lr = 3e-4`)**:
  * Updated the default `lr` in `LuminaV` across Python (`DEFAULT_LR = 3e-4`) and Rust (`LuminaConfig::default()`, `ParamGroup::new()`) from `8e-4` to `3e-4` for broader stability across standard transformer and vision workloads.

### Fixed
- **NumPy `state_dict()` Indexing & Float16 State Decoding**:
  * Replaced memory-address pointer keys (`id(p)`) in NumPy `state_dict()` / `load_state_dict()` with deterministic `(group_idx, param_idx)` integer indices so checkpoints survive process restarts.
  * Updated `fuse_tensors=True` `state_dict()` export to clone per-parameter slices into standalone storage rather than exporting views pinned to the full contiguous bucket.
  * Tagged raw 16-bit integer state buffers with `_fp16_state_format = "bf16_bits"` so IEEE `float16` checkpoints are distinguished from bit-cast `bfloat16` integer buffers during `load_state_dict()`.
- **Triangle Family (`T1` / `T2`) Kernel Dispatch & Prewarming**:
  * Fixed Triton `T2` single-pass wrapper to pass the configured `eps` scalar to `_lumina_t2_fused_single_pass_kernel`.
  * Added `is_triangle` branching to `_lumina_tdclm_pass2_kernel` and `_lumina_post_step_ema_kernel` so `buffer="T1"` at `step=1` with `cautious=True` uses the rational update bound $\tilde{m} _ t / \mathcal{E} _ t^{(\text{T1})}$ instead of $\tanh$.
  * Updated `_prewarm_all_configs` to pre-compile `_lumina_t1_single_pass_kernel` and `_lumina_t2_fused_single_pass_kernel` when `buffer="T1"` or `"T2"`, and routed `ExecutionMode::Vulkan` for `T1`/`T2` to the SIMD triangle implementation instead of the `tanh` shader.
- **Contiguous Bucket Fusion (`fuse_tensors=True`) & Hot-Path Overhead**:
  * Deduplicated shared/tied parameters during bucket construction, skipped weight decay and parameter mutation on sub-slices where `p.grad is None`, and disabled in-place `p.data` rebinding when `torch.compiler.is_compiling()` is active.
  * Guarded inner Rayon chunk parallelism in `luminav-simd` with `rayon::current_thread_index().is_none()` to avoid nested thread-pool contention during multi-parameter FFI steps, and cached validated parameter-group signatures (`_validated_sig`) in `LuminaV.step()`.

---

## [1.1.1] - 2026-11-07

### Added
- **Tiled Rational Attention (`ra_attention`, `flash_ra_attention`, `rational_attention`, `pade_attention`)**:
  * Added functional `ra_attention` in `luminamoon.nn` (`luminamoon.nn.ra_attention`) and updated `RaAttention.forward` to evaluate Cayley-Padé rational attention without materializing full $[B, H, N_Q, N_K]$ intermediate tensor chains in GPU global memory.
  * **Triton 2-Pass SRAM Tiled Kernels (`_flash_ra_attn_fwd_kernel`, `_flash_ra_attn_bwd_dq_kernel`, `_flash_ra_attn_bwd_dkdv_kernel`)**: Computes row-wise maximum $M_i = \max_k S _ {ik}$ and first-argmax index $m_i^*$ in Pass 1, then evaluates the denominator sum $Z_i = \sum_k \phi _ {\text{Ra}}(M_i - S _ {ik})$ and weighted value accumulator $\sum_k \phi _ {\text{Ra}}(M_i - S _ {ik}) V_k$ in Pass 2 to form $O_i = Z_i^{-1} \sum_k \phi _ {\text{Ra}}(M_i - S _ {ik}) V_k$ while skipping key/value tiles outside the compact support window ($u _ {\text{min}} \ge 1$, i.e. $\Delta _ {ij} \ge 16$).
  * **Query-Chunked PyTorch Fallback**: Automatically partitions queries into bounded chunks (`q_chunk_size=128`) with tile-level backward recomputation when running on CPU, with non-power-of-two head dimensions, with attention dropout (`dropout_p > 0`), or when an explicit additive `attn_mask` is provided, supporting broadcastable mask shapes and asymmetric value head dimensions ($D_v \neq D _ {qk}$).
  * **`torch.compile` (`fullgraph=True`) Compatibility (`_is_torch_compiling`)**: Added TorchDynamo compilation detection across `RaNorm`, `ra_tanh`, `PosRaGLU`, `ra_softmax`, and `ra_attention` to bypass untraceable PyO3 C-extension calls during graph capture and deduplicate aliased $(Q, K, V)$ tensor inputs before `autograd.Function.apply`.

### Changed
- **Closed-Form Analytical Autograd for `ra_softmax` (`_RaSoftmaxFunction`, `_ra_softmax_bwd_kernel`)**:
  * Replaced standard PyTorch autograd graph construction across the 8 intermediate operations (`delta`, `u`, `num`, `den`, `q`, `q2`, `q4`, `phi`) with a custom `torch.autograd.Function` (with row-chunked fallback at `_MAX_CHUNK_ELEMENTS = 4_194_304`) that saves only the input tensor $x$ and output probabilities $P$, reducing backward-pass activation memory by $8\times$.
  * Computes closed-form gradients using the analytical derivative of the Cayley-Padé kernel together with the shift-invariance correction at the first-argmax index $m_i^*$:

    $\displaystyle w _ {ij} = -\frac{16 \cdot \mathrm{scale}}{1 - u _ {ij}^2} \mathbb{I}(u _ {ij} < 1), \qquad dS _ {ij}^{\text{direct}} = -P _ {ij} \, w _ {ij} \left(dP _ {ij} - \sum_k P _ {ik} \, dP _ {ik}\right)$

    $\displaystyle \frac{\partial \mathcal{L}}{\partial S _ {ij}} = dS _ {ij}^{\text{direct}} - \mathbb{I}(j = m_i^*) \sum_k dS _ {ik}^{\text{direct}}$

---

## [1.1.0.post3] - 2026-11-07

### Changed
- **Academic Citation Consolidation**:
  * Removed redundant `CITATION.cff` metadata file to consolidate citation records directly into Zenodo (DOI: [`10.5281/zenodo.23978801`](https://doi.org/10.5281/zenodo.23978801)) and repository `README.md`.
- **Data Engine Version Introspection (`python/luminamoon/data/version.py`)**:
  * Streamlined data version checking so `get_version()` directly returns the active package version string without disk or mutable state side effects.
  * Maintained full backward compatibility for `list_versions()` and `set_version()` with informative `DeprecationWarning` notices explaining that the data engine operates on the unified native SIMD implementation.
  * Removed internal cache directory cloning and dynamic module loading routines from `~/.cache/luminamoon/versions`.
  * Updated `data/README.md` to document direct version inspection via `luminamoon.data.get_version()`.
- **Documentation & Technical Guides**:
  * Rewrote technical guides, component documentation, and reference overviews across `docs/` and `data/docs/` in direct, humble, and accessible language for human readability.
  * Preserved core algorithmic identities including the Triangle Family, Triangle Inequality Envelope, Gradient-Momentum Residual, and Triangle-Defect Penalty without inflated descriptors.
  * Normalized data engine documentation in `python/luminamoon/data` and `data/` to consistent English terminology.
  * Aligned the MinHash documentation in `docs/dataloader/sources_and_streaming/README.md` with the Rust implementation using XXH3-64 seed multipliers.

### Refined
- **Evaluation Specification Artifacts (`eval/`)**:
  * Updated `eval/lso_eval_specification.tex` with refined layout and mathematical notation.
  * Added updated compiled specification manuscript `eval/LSO_Eval.pdf` and removed legacy PDF files.
  * Aligned `tools/sync_huggingface.py` and `eval/README.md` to track `eval/LSO_Eval.pdf`.
- **PosRaGLU Activation Gating (`luminamoon.nn`)**:
  * Added explicit positive anchor support ($b > 0$) for `pos_ra_gate` and `PosRaGLU`, preserving unit derivative at the origin while bounding output in $(0, 1)$.

### Fixed
- **Markdown Parameter Table Pipe Escaping**:
  * Escaped pipe characters in inline code notation (`\|d_t\| = \|g_t - m_{t-1}\|`) within the README parameter table to prevent GitHub Flavored Markdown (GFM) table parsers from prematurely splitting table cells.
- **Static Type Analysis (`luminamoon.nn._compat`)**:
  * Declared `_rs_engine` at module scope with multi-tier import fallbacks to eliminate Pyright unresolved import warnings.

### Infrastructure
- **Continuous Integration & Release Automation**:
  * Added Python runtime setup to the Rust test workflow in `.github/workflows/ci.yml` so linkers reliably locate shared Python libraries during PyO3 FFI tests on updated runner images.
  * Streamlined GitHub Release note generation by eliminating redundant boilerplate headers and prioritizing direct changelog entries.

---

## [1.1.0.post2] - 2026-11-05

### Fixed
- **Rust Arrow & Parquet Dependencies (`RUSTSEC-2026-0442`)**:
  * Updated `parquet`, `arrow-array`, `arrow-schema`, and `arrow-ipc` to `60.1.0` in workspace manifests (`Cargo.toml` and `Cargo.lock`).
  * Resolves advisory **RUSTSEC-2026-0442** (CVE-2026-111959) in `arrow-data`, preventing potential out-of-bounds reads when validating RunEndEncoded arrays during dataset ingestion.

---

## [1.1.0] - 2026-11-04

### Added
- **Hardware-Accelerated Triangle Family Fused Triton Kernels (GPU JIT & Rust AOT)**:
  * **Python JIT (`_lumina_t1_single_pass_kernel`, `_lumina_t2_fused_single_pass_kernel`)**: Added dedicated fused register kernels for the Triangle Family (`buffer="T1"` and `buffer="T2"`), replacing eager PyTorch chunking and removing CPU-GPU `.item()` sync stalls (in internal development tests, reducing T2 step latency from ~20.7 ms to ~0.9–1.0 ms; no public benchmarks are published yet).
  * **Rust Triton AOT Crate (`luminav-triton-aot`)**: Added Ahead-Of-Time compiled kernels for `T1` and `T2` across 12 architectures (Turing, Ampere, Ada, Hopper, Blackwell, CDNA, RDNA3), expanding the embedded manifest to 96 binary artifacts.
- **Version Capability Checks**:
  * Enforced specification capabilities across historical LuminaV algorithm versions (`1.6.0`, `1.5.5`, `1.5.4`, `1.5.3`): locking to `1.5.4` or `1.5.5` rejected features introduced in later versions (such as `buffer="T2"` or `fuse_tensors=True`) to keep older runs reproducible.
- **Ra-Family (Rational, Tanh-Free & Square-Root-Free Neural Architecture)**:
  * **Zero Mandatory PyTorch Dependency**: The `luminamoon` package remains lightweight (~2.4 MB) with zero required dependencies (`dependencies = []`). The new `luminamoon.nn` module automatically detects the runtime environment (`_compat.py`), inheriting from `torch.nn.Module` when PyTorch is installed, or falling back to standalone NumPy buffers when PyTorch is absent.
  * **`RaNorm` (`luminamoon.nn.RaNorm`)**: Token normalization using $L_1$ mean absolute deviation instead of root-mean-square. Eliminates square-root evaluations and amortizes a single scalar reciprocal per token vector.
  * **`RaBatchNorm2d` (`luminamoon.nn.RaBatchNorm2d`)**: 2D batch normalization using cross-batch mean absolute deviation (MAD). Includes inference weight folding (`fold_into_conv`) that merges running statistics into preceding `Conv2d` layers with zero additional inference latency.
  * **`RaTanh` & `ra_tanh`**: Rational hyperbolic tangent with non-vanishing algebraic gradient tails $O(1 / |x|^3)$ and unit derivative at origin.
  * **`RaGELU` & `ra_gelu`**: Rational GELU activation using rational polynomial approximations.
  * **`PosRaGLU` (`luminamoon.nn.PosRaGLU`)**: Gated Linear Unit with strictly positive rational gating bounded in $(0, 1)$. Eliminates quadratic activation outlier explosion for stable low-precision (INT4/FP8) quantization.
  * **`RaGLU` & `TriGLU`**: Standard and triple rational gated linear unit variants.
  * **`RaAttention` & `RaAttn` (`luminamoon.nn.RaAttention`, `luminamoon.nn.RaAttn`)**: Multi-head attention using Cayley-Padé rational softmax. Supports causal masking, QK-Norm (`qk_norm=True`), dropout, and custom head dimension scaling.
  * **`ra_softmax` (`luminamoon.nn.ra_softmax`)**: Rational softmax with compact support for $\Delta \ge 16$, keeping the sum of numerators $\ge 1.0$ without requiring an epsilon floor.
  * **Dual Hardware Acceleration (Triton JIT GPU & Rust AVX-512/AVX2 SIMD CPU)**:
    - Added Triton GPU kernels (`_ra_norm_fwd_kernel`, `_pos_ra_glu_fwd_kernel`, `_ra_softmax_fwd_kernel`) in `luminamoon.nn.triton_kernels` for register-fused execution without intermediate global memory roundtrips.
    - Added native Rust SIMD kernels in `luminav-simd` with AVX2/FMA vectorization and PyO3 bindings for high-throughput CPU token normalization and rational softmax.
- **Academic Aliases (`luminamoon.nn`)**:
  * Exported standardized academic aliases across neural components: `L1Norm`, `L1LayerNorm`, `L1BatchNorm2d`, `RationalTanh`, `rational_tanh`, `RationalGELU`, `rational_gelu`, `RationalGLU`, `BoundedRationalGLU`, `rational_softmax`, `pade_softmax`, `RationalAttention`, and `PadeAttention`.
- **Theoretical References & Literature Documentation**:
  * Added `references/README.md` and `references/bibliography.bib` documenting literature mappings and rational approximations, paired with `docs/references.md` in the documentation.
- **Empirical Evaluation**:
  * Updated `eval/LSO-Eval.pdf` with the latest benchmark convergence findings and empirical evaluation report.
- **Unit Tests**: Added 32 unit tests in `tests/test_nn_ra_family.py` covering mathematical invariants, convolution folding, isolated zero-torch subprocess execution, and hardware introspection.

### Changed
- **Security Policy**: Streamlined `SECURITY.md` supported version matrix (`luminamoon >= 1.1.0`, `luminav >= 1.6.0`) with simplified reporting guidelines.

---

## [1.0.9] - 2026-11-03

### Added
- **LuminaV v1.6.0 — T-FAMILY (Triangle Family) tanh-free Modes (`buffer="T1"` & `buffer="T2"`)**:
  * **`buffer="T2"` (2-Buffer Triangle Family Mode)**: Keeps the 2-buffer state (`exp_avg` and `exp_avg_sq`) without using $\tanh$. Computes the gradient-momentum residual $d_t = g_t - m _ {t-1}$ and bounds the lookahead update via the **Triangle Inequality Envelope**:

    $\displaystyle \mathcal{E} _ t^{(\text{T2})} = w_1 |m _ {t-1}| + w_2 |g_t| + 0.5\lambda |d_t| + 0.5\lambda \sigma_t + \epsilon _ {\text{eff}}, \qquad u_t^{(\text{T2})} = \frac{\tilde{m} _ t}{\mathcal{E} _ t^{(\text{T2})}} \in (-1, 1)$

    By the Triangle Inequality, $|w_1 m _ {t-1} + w_2 g_t| \le w_1 |m _ {t-1}| + w_2 |g_t| \le \mathcal{E} _ t^{(\text{T2})}$, which keeps the update step $u_t^{(\text{T2})}$ within $(-1, 1)$ without evaluating $\tanh$. The term $0.5\lambda |d_t|$ acts as a **triangle-defect penalty**, while $0.5\lambda \sigma_t$ dampens belief-variance dispersion.
  * **`buffer="T1"` (1-Buffer Triangle Family Mode)**: Pairs the single-buffer **Triangle-Defect** denominator ($\mathcal{E} _ t^{(\text{T1})} = w_1 |m _ {t-1}| + w_2 |g_t| + \lambda |d_t| + \epsilon _ {\text{eff}}$ with residual $d_t = g_t - m _ {t-1}$) with the rational update bounds below via the Triangle Inequality, eliminating the second-moment accumulator ($v_t$) and reducing optimizer state memory by 50%.
  * **Rational Update Bounds (for `T1` & `T2`)**: Replaces $\tanh$ and $\sqrt{\cdot}$ in the coordinate, radial, and FP16 update bounds with simple rational formulas across Rust, PyTorch, FSDP, and NumPy:

    $\displaystyle b_i = \mathrm{bound} _ {\text{ratio}} \cdot (|w_i| + 10^{-2}), \qquad \Delta w_i = \frac{b_i (b_i + |s_i|) s_i}{b_i (b_i + |s_i|) + s_i^2}, \qquad \mathrm{scale} _ {\text{radial}} = \frac{1 + r}{1 + r + r^2}$
- **Backward Compatibility**:
  * Existing code and checkpoints using `buffer=2` (default), `buffer=1`, or `version="1.5.5"` continue to work as before with identical outputs and `state_dict()` compatibility.

---

## [1.0.8.post1] - 2026-10-30

### Fixed
- **PyPI Discovery Description & Package Metadata**:
  * Updated `pyproject.toml` distribution `description` to prominently highlight LuminaV low-precision BF16/FP16 optimization, zero-copy multimodal dataset streaming, and native Rust SIMD, Vulkan, and Triton acceleration.
- **Un-fused Bucket Cap Configuration Warning**:
  * Added protective `UserWarning` in `LuminaV.__init__` when `bucket_cap_mb` is explicitly configured while `fuse_tensors=False`, preventing developer confusion regarding memory bounding scope on uncoalesced parameter tensors.

---

## [1.0.8] - 2026-10-29

### Added
- **LuminaV v1.5.5 Contiguous Bucket Fusion (`fuse_tensors=False`) & Triton JIT Pre-Warmup (`prewarm_jit=True`)**:
  * Added opt-in `fuse_tensors: bool = False` in `LuminaV` to coalesce fragmented parameter groups into contiguous 1D buffers (`flat_p`, `flat_g`, `flat_m`, `flat_v`, `flat_mp`) with zero-copy tensor views, in-place `zero_grad()` pointer preservation, and LSO-Eval Stage II compliant `state_dict()` / `load_state_dict()` round-tripping.
  * Added `prewarm_jit: bool = True` (enabled by default) in `LuminaVGpuMixin._prewarm_all_configs` to pre-compile Triton GPU kernels (`step=1` two-pass and `step=2+` fused single-pass + post-step EMA) on 64-element dummy tensors (`lr=0.0`) during `__init__()`.
  * Isolated `_prepare_triton_buffers` state lookup via `self.state.get(p)` to prevent contiguous bucket or warmup buffers from polluting `self.state`.
- **Bounded Bucket Chunking (`bucket_cap_mb = 500.0`) & Sequential In-Place Migration**:
  * Added `bucket_cap_mb: float = 500.0` in `LuminaV` to partition contiguous parameter coalescing into bounded chunk buckets (maximum 500 MB per bucket), preventing monolithic VRAM allocation spikes on large models (e.g. 4B+).
  * Implemented `_partition_into_bounded_chunks` with isolated single-tensor handling for huge layers (e.g. large embedding matrices).
  * Implemented sequential in-place migration per parameter inside chunks with immediate dereferencing (`del old_data`, `del old_grad`, `del conv_m`, `del conv_v`) and `gc.collect()`, ensuring that peak transient memory spikes during initialization never exceed 1 chunk (max 500 MB).

---

## [1.0.7] - 2026-10-29

### Added
- **LuminaV v1.5.4 Specification Upgrade**: Upgraded the bundled LuminaV Optimizer specification to `v1.5.4`, removing `centered_defect` and its global reduction kernels (`_lumina_diff_sum_kernel`, `diff_sum.comp`, `reduce_diff_sum_simd`) across Rust core, SIMD, Vulkan 1.3/1.4, Triton AOT/JIT, PyTorch, and NumPy backends to reduce per-step latency.
- **In-Container Native Bitwise-BF16 State Promotion**: Added native Bitwise-BF16 state promotion for pure `FP16` execution (`dtype_mode == 2`, `master_weights=False`) across Rust core, AVX-512/AVX2 SIMD, Vulkan 1.3/1.4 compute shaders, Triton kernels, PyTorch fallback, and standalone NumPy, preserving the 16-bit container memory footprint (zero extra VRAM) while expanding state dynamic range to 8-bit exponent ($1.18 \times 10^{-38}$).
- **Cross-Precision Checkpoint Handshake**: Added `_convert_torch_state_buffer` in `luminamoon.optimizer.luminav` for state conversions during `load_state_dict` and `step` between `master_weights=False` (`torch.float16` Bitwise-BF16) and `master_weights="full"` (`torch.float32` / `torch.bfloat16`).
- **Hardware Parity & Regression Tests**: Added `test_vulkan_parity_dual_fp16_native_bf16_state_131072_5steps` and `test_vulkan_parity_tdclm_fp16_native_bf16_state_131072_5steps` in `vulkan_parity.rs` and `run_pure_fp16_native_bf16_state_tests` in `test_end_to_end_training.py`.

### Fixed
- **FP16 Convergence Stability & Loss Reset Mitigation**: Resolved sudden loss reset to $\ln(V)$ during convergence in pure `FP16` mode by eliminating second-moment underflow and unifying adaptive denominator epsilon (`effective_eps = eps = 1e-8`) across all execution backends (fixes #65).
- **Scalar Reference Parity Synchronization**: Fixed state quantization mode propagation in CPU scalar reference `fused_single_pass` path (`dual.rs` and `tdclm.rs`), maintaining mathematical parity between CPU scalar and GPU Vulkan shaders.
- **Headless CI Vulkan Detection Guard**: Added `LuminaV.detect_hardware()["vulkan_available"]` check in end-to-end tests to prevent false failures on headless CPU runners.

---

## [1.0.6.post1] - 2026-10-26

### Fixed
- **Prefetcher Batch ID Synchronization**: Fixed batch ID drift in `ResumablePipeline` during async prefetching (`prefetch_batches > 0`) by tagging each queue item with `(batch_payload, batch_id)` and synchronizing `self._active_batch_id` on consumption, eliminating premature coordinate commits and `UnknownBatchId` errors.
- **Data Engine Fallback Parity**: Fixed `StreamDeduplicator.count` callable signature in `luminamoon.data.fallbacks.dedup` (and high-level wrapper polymorphic dispatch), restored RAM staging in `StateTracker.update(..., batch_id=1)`, and aligned `fused_pipeline_process_batch` with two-stage staging and `commit_dedup` gating.
- **Optimizer Hyperparameter Constants**: Explicitly populated complete default hyperparameter constants in `luminamoon.optimizer.constants`.
- **Version Synchronization Tooling**: Added `--check` mode and PEP 440 validation in `tools/sync_version.py` to prevent accidental version string corruption.

---

## [1.0.6] - 2026-10-26

### Added
- **Python 3.15 Classifier Support**: Added `Programming Language :: Python :: 3.15` to package metadata in `pyproject.toml`.
- **O(1) Deduplication Membership Check**: Added `TwoStageDeduplicator::is_seen` in `data/src/dedup.rs` and wired `PyStreamDeduplicator::is_seen` to avoid $O(N)$ hash-vector exports.

### Changed
- **PROJECT LOOMY Rebranding & Author Standardization**: Standardized project branding to **PROJECT LOOMY** (`Loomy(luminamoon)`) with **Silver Moon (`@cloverxion`)** listed first as lead author followed by **Lumina Moon (`@cloverx-id`) contributors** across documentation and manifests.
- **Optional Dependency Import Diagnostics**: Wrapped `numpy`, `torch`, `pyarrow`, and `polars` imports in `StringTensor` export methods with clear installation hints.
- **Fallback Signature Parity**: Aligned `suggest_closest_matches` (with Damerau-Levenshtein edit-distance ranking) and `postprocess_and_dedup_records` return tuple `(cleaned_unique, newly_committed)` in `luminamoon.data.fallbacks` with Rust FFI and `_stubs.py`.

### Fixed
- **WAL & GPU Buffer Validation**: Added byte-alignment validation (`% 8 == 0` for `.dedup` WAL files, `% 4 == 0` for GPU `uint32` offset buffers), pre-commit offset seeking in `DualMetadataManager::commit_gpu_batch`, and `StringView16` field encapsulation (`pub(crate)`), inline length clamping, and saturating `u32` offset arithmetic in `data/src/string_tensor.rs`.
- **Data Pipeline & Collate Fixes**: Fixed WAL double-commit skip in `fused_process_batch`, added missing column typo suggestions and `bytes` decoding in `_extract_text`, auto-populated `tokenizer.pad_token = tokenizer.eos_token` when missing, restored resume coordinates in `ResumablePipeline`, and eliminated background prefetcher queue timeout drops.

---

## [1.0.5.post1] - 2026-10-25

### Changed
- **Modular Data Processing Engine**: Decomposed the monolithic data processing fallback layer in `luminamoon.data` into dedicated submodules under `fallbacks/` (`cleaner.py`, `quality.py`, `dedup.py`, `minhash.py`, `masker.py`, `coordinate.py`, `tracker.py`, `string_tensor.py`, `fused.py`, `serialization.py`, `helpers.py`), preserving backward compatibility.
- **Updated Algorithm Changelog**: Updated `LUMINAV_ALGORITHM_CHANGELOG.md` with detailed mathematical formulation and parameter comparisons between 1.3.3 and 1.5.3.
- **PEP 440 Post-Release Synchronization**: Bumped package distribution version to `1.0.5.post1`.

---

## [1.0.5] - 2026-10-24

### Added
- **In-Editor Docstrings (`luminav.py`)**: Added Google-style docstrings across `LuminaV.__init__`, `step`, `zero_grad`, `state_dict`, `load_state_dict`, and `detect_hardware`, providing IDE autocomplete tooltips and default hyperparameter values.
- **Hyperparameter Quick Reference (`README.md`)**: Added a structured default parameter reference table directly to the main repository README.
- **Dedicated Dual-Track Changelog Directory (`changelogs/`)**: Separated release documentation into `SOFTWARE_CHANGELOG.md` (package releases) and `LUMINAV_ALGORITHM_CHANGELOG.md` (algorithm specification history).
- **Explicit Algorithm Specification Constant (`LuminaV.ALGORITHM_SPEC`)**: Added `LuminaV.ALGORITHM_SPEC = "1.5.3"` to clearly distinguish the mathematical specification version from the software package version.

### Changed
- **Unified Software Version Synchronization (`1.0.5`)**: Synchronized `luminamoon.__version__`, `luminamoon.data.get_version()`, `pyproject.toml`, and `Cargo.toml` to a single source of truth (`1.0.5`).
- **Offline Version Resolution (`version.py`)**: Removed runtime HTTP GitHub file fetching from `luminamoon.optimizer.version` and `luminamoon.data.version`, allowing offline execution in air-gapped HPC clusters.

### Security
- **Upgraded `setuptools` (`84.0.0` -> `84.1.0`)**: Patched development dependency `setuptools` in `requirements.txt` to resolve `GHSA-xmj3-9gf7-h52w` (`CWE-22`).

---

## [1.0.4] - 2026-10-24

### Added
- **Free-Threaded CPython (No-GIL / PEP 703) Support**: Verified compilation and runtime execution of native `abi3t` / free-threaded wheels on Python `3.14t` and `3.15t`.
- **Rust Core Invariant Tests**: Added `optimizer/crates/luminav-core/tests/core_tests.rs` covering PRNG seed determinism, Padé rational $\tanh$ bounds, scratch buffer EMA smoothing, and Levenshtein typo suggestions.
- **PyPI Project URLs & Contributors Metadata**: Added `Homepage`, `Repository`, `Issues`, `Documentation`, and `Changelog` links alongside `Lumina Moon (cloverx-id) Contributors` to `pyproject.toml`, `Cargo.toml`, and `LICENSE`.

### Changed
- **Rust Workspace Modularization**:
  - Decomposed `luminav-core/src/reference_cpu.rs` into `reference_cpu/{mod, dual, tdclm}.rs`.
  - Decomposed `luminav-simd` (`avx2.rs`, `avx512.rs`, `parallel.rs`) into dedicated submodule directories (`dual.rs`, `tdclm.rs`, `mod.rs`).
  - Extracted Vulkan UMA step dispatches into `luminav-vulkan/src/{dual, tdclm}.rs`.
  - Decomposed `optimizer/src/python_ffi.rs` into `python_ffi/{config_parser, extract, worker, mod}.rs`.
- **Python Package Modularization**:
  - Split `luminav.py` into `standalone.py`, `validation.py`, and `numpy_backend.py`.
  - Split `gpu_backend.py` into `fsdp_sync.py`, `torch_ops.py`, and `triton_kernels.py`.
  - Added cross-platform cache directory resolution (`LOCALAPPDATA` on Windows, `XDG_CACHE_HOME` on POSIX).
- **Reference Implementation Restructuring**:
  - Decomposed monolithic `optimizer/reference/luminav_v153.py` (3,996 lines) into `core/`, `kernels/`, `single_backend/`, `triton_backend/`, and `utils/`.

---

## [1.0.3] - 2026-10-21

### Added
- **Two-Stage Deferred Release Pipeline**: Implemented draft GitHub release artifact staging on tag push (`v*`) with automated PyPI publication triggered upon release publication.

### Fixed
- **SIMD Finite BF16 Clamps**: Tightened AVX-512 and AVX2 finite clamp boundaries prior to BFloat16 stochastic rounding.
- **Build Wheel Privacy Sanitizer**: Added automated local path scrubbing in `tools/build_wheel.py` without modifying compiled ELF/PE/Mach-O relocation tables.

---

## [1.0.2.post2] - 2026-10-20

### Fixed
- **Dynamic Tag Versioning**: Added `tools/sync_version.py` to synchronize `pyproject.toml` and `_version.py` directly from Git release tags during CI wheel builds.

---

## [1.0.2.post1] - 2026-10-20

### Fixed
- **PEP 440 Post-Release Compliance**: Standardized version regex and enabled `skip-existing: true` on PyPI publishing workflows.

---

## [1.0.2] - 2026-10-20

### Added
- **Modular `luminamoon.data` Engine**: Added SIMD text normalization (`TextCleaner`), Shannon entropy & symbol heuristic filtering (`QualityFilter`), two-stage XXH3-64 exact deduplication (`StreamDeduplicator`), 64-permutation MinHash LSH fuzzy deduplication (`MinHashDeduplicator`), PII masking (`PIIMasker`), 128-byte Ping-Pong crash recovery (`StateTracker`), and dual-layout `StringTensor` (CPU 16-byte Umbra `StringView` & GPU contiguous offset+payload buffers).
- **LuminaV v1.5.3 Engine Integration**: Integrated the Rust AVX-512/AVX2 SIMD, Vulkan 1.3/1.4 UMA compute, and Triton AOT/JIT backends.

---

## [1.0.1] - 2026-10-20

### Added
- Initial monorepo release unifying the `luminamoon` Universal DataLoader and `LuminaV` Optimizer under a single Rust + Python workspace.
