# LuminaV Optimizer: Developer Architecture & Engineering Guide

This directory contains internal technical documentation for contributors working on the **LuminaV Optimizer** subsystem within the Lumina Moon workspace.

---

## 1. Subsystem Architecture & Modularity

The optimizer is structured as a layered system with a Python framework interface and a Rust Cargo workspace (`optimizer/crates/`):

```mermaid
flowchart TD
    PyGPU["PyTorch GPU Tensors (CUDA / ROCm / XPU / MPS)"] --> GPUDir["Python GPU Dispatcher (backends/gpu.py + FSDP Sync)"]
    GPUDir --> TritonJIT["Triton JIT Multi-Tensor Kernels (CUDA / ROCm / XPU)"]
    GPUDir --> Eager["PyTorch Eager Fallback (Any PyTorch Device)"]

    PyCPU["PyTorch CPU Tensors (Host Memory)"] --> FFI["LuminaV PyO3 abi3t FFI (py.detach)"]
    NumPy["NumPy 2.x Arrays (Buffer Protocol)"] --> FFI
    FFI --> Dispatcher["Rust Runtime Capability Router (luminav-dispatch)"]
    Dispatcher --> TritonAOT["Triton AOT ELF64 GPU (CUDA / ROCm, N >= 16,384, cautious=True)"]
    Dispatcher --> CubeCL["CubeCL Portable GPU (WGPU/Vulkan/Metal/CUDA/HIP, N >= 16,384)"]
    Dispatcher --> SIMD["Rayon CPU SIMD (AVX-512 / AVX2 / NEON)"]
    Dispatcher --> Scalar["Reference Scalar Core (Fallback)"]

    TritonJIT & Eager & TritonAOT & CubeCL & SIMD & Scalar --> Math["CLM, TD-CLM & Triangle Family (T1/T2) Update (Math v2.0.0)"]
```

---

## 2. Directory Navigation & Technical Specs

| Module | Crate / Path | Focus & Core Invariants | Spec Document |
| :--- | :--- | :--- | :--- |
| **Core Math** | `luminav-core` | Analytical CLM/TD-CLM & Triangle Family (`T1`/`T2`), CWD, RTV, opt-in pairwise Cayley RPM, `bound_floor`, MurmurHash3-style + 3D Weyl-Kronecker PRNG | [01. Core & Math](core/README.md) |
| **SIMD Vectorization** | `luminav-simd` | x86_64 AVX-512 / AVX2 and ARM64 NEON intrinsics, tail masks, Rayon chunking, cache alignment | [02. SIMD](simd/README.md) |
| **CubeCL Portable GPU** | `luminav-cubecl` | Optional CubeCL `0.11.4` kernels (`wgpu`, Vulkan, Metal, CUDA, HIP, CPU) for optimizer and NN ops | [03. CubeCL](cubecl/README.md) |
| **Triton AOT & Drivers** | `luminav-triton-aot` | 182 compiled CUDA/ROCm ELF64 binaries, constexpr validation, dynamic CUDA/HIP drivers, C-API | [04. Triton AOT](triton_aot/README.md) |
| **Hardware Dispatch** | `luminav-dispatch` | Runtime capability probing (`detector.rs`), 16,384-element threshold, routing | [05. Dispatch](dispatch/README.md) |
| **Python FFI Bridge** | `optimizer/src/` | PyO3 0.30+, `py.detach()`, byte-range pointer anti-aliasing, scratch contiguity checks | [06. Python FFI](python_ffi/README.md) |
| **Python Engine & GPU** | `python/luminamoon/optimizer/` | PyTorch/NumPy interop, `config.py`, `migration.py`, `buckets.py`, modular backends (`gpu.py`, `eager.py`, `fsdp.py`, `numpy_backend.py`, `triton/`), FSDP1/FSDP2/HSDP sync | [07. Python Runtime](python_runtime/README.md) |

---

## 3. Developer Invariants & Coding Standards

1. **Memory Safety & Buffer Access**:
    - Pointers passed across the FFI boundary are checked for alignment.
    - Mutable parameter pointers, gradient pointers, and accumulator buffers are checked to ensure they do not overlap.
2. **Deterministic Stochastic Rounding**:
    - Every parameter uses spatial seeds derived via `derive_spatial_seeds(base_seed, param_idx)` and `derive_variance_seed(seed_m)` paired with 3D Weyl-Kronecker step offsets (`derive_weyl_step_offsets(step)`), keeping results deterministic per backend (`0.0` bit-exact across Rust Scalar, AVX-512 SIMD, and CubeCL CUDA on 16-bit modes, and `<= 1 ULP` across Triton, PyTorch Eager, and NumPy due to FMA vs non-FMA rounding).
3. **Low-Precision State Management**:
    - Single-buffer TD-CLM (Triangle-Damped Convex Lookahead Momentum) combines the triangle-inequality upper bound ($\lvert w_1 m _ {t-1} + w_2 g_t \rvert \le w_1\lvert m _ {t-1}\rvert + w_2\lvert g_t\rvert$) with an $L_1$ gradient-momentum residual damping penalty $\mathcal{E} _ t = \beta_1^2 \lvert m _ {t-1} \rvert + (1 - \beta_1^2) \lvert g_t \rvert + \lambda \lvert g_t - m _ {t-1} \rvert + \epsilon _ {\text{eff}}$ to omit the second-moment accumulator buffer ($v$), reducing optimizer state memory by 50% compared to two-buffer mode.
4. **GIL Release**:
    - Multi-core Rust operations execute inside `py.detach()`, releasing the CPython GIL during computation.

---

## 4. Local Build & Test Verification

```bash
# Build release extension locally
maturin develop --release

# Run Rust crate unit and parity tests
cargo test --workspace

# Run standalone NumPy tests
python optimizer/tests/test_standalone_numpy.py

# Run PyTorch integration tests
python optimizer/tests/test_end_to_end_training.py
```
