# LuminaV Optimizer v2.0.0 (luminamoon v2.1.4)

LuminaV is a numerical optimization library for low-precision training (native BF16 without FP32 master weights, and FP16 with Bitwise-BF16 internal state encoding alongside `GradScaler` for external model passes). Using MurmurHash3-style + 3D Weyl-Kronecker bitwise stochastic rounding, it supports hardware execution across CPU SIMD (AVX-512, AVX2, ARM64 NEON), CubeCL portable GPU compute (`wgpu`, Vulkan, Metal, CUDA, HIP), and Triton AOT/JIT GPU kernels, with buffer interoperability for NumPy and PyTorch.

## Features

- **Contiguous Bucket Fusion & JIT Pre-Warmup**: Optionally coalesces parameter groups into 1D contiguous allocations (`fuse_tensors=True`) partitioned into bounded chunks (`bucket_cap_mb=500.0`) to improve memory/TLB locality on models with many small tensors (on GPU, updates still dispatch per-slice via the multi-tensor kernel), and pre-warms Triton JIT kernels during initialization (`prewarm_jit=True`).
- **Opt-In In-Backward Stepping (`attach_in_backward`)**: For PyTorch >= 2.1 autograd models, `opt.attach_in_backward()` (`InBackwardController`) registers `Tensor.register_post_accumulate_grad_hook` callbacks to step each parameter as soon as its gradient finishes accumulating and clear `param.grad = None` when `clear_grad=True`, preserving `MATH_VERSION = "2.0.0"` update math.
- **Dual-Buffer CLM, Single-Buffer TD-CLM & Triangle Family (T-Family, `T1` / `T2`)**: Implements **Convex Lookahead Momentum (CLM)** (`buffer=2`), **Triangle-Damped Convex Lookahead Momentum (TD-CLM)** (`buffer=1`), and the `tanh`-free **Triangle Family** (`buffer="T2"` 2-Buffer Triangle Family Mode and `buffer="T1"` 1-Buffer Triangle Family Mode using the triangle-inequality upper bound $\lvert w_1 m _ {t-1} + w_2 g_t \rvert \le w_1\lvert m _ {t-1}\rvert + w_2\lvert g_t\rvert$, $L_1$ gradient-momentum residual damping penalty, and rational update bounds). Single-buffer modes (`1` and `"T1"`) reduce optimizer state memory by 50% compared to two-buffer modes (`2` and `"T2"`).
- **Cautious Weight Decay, RTV, RPM & Configurable Bound Floor**: Supports optional `cautious_weight_decay=True`, Rational-Tempered Variance (`variance_type="rtv"`, `variance_temper=3.0`) for 2-buffer modes, Rotational Pre-Conditioned Momentum (`momentum_type="rpm"`, pairwise Cayley rotation on adjacent coordinates with no extra state), and configurable coordinate (element-wise) `bound_floor=1e-2`.
- **Optional Framework Dependencies**: The core package ships with `dependencies = []`; PyTorch, NumPy, and Triton are optional extras.
- **Hardware Acceleration**:
  - **x86_64 & ARM64 CPU**: AVX-512, AVX2+FMA, and ARM64 NEON SIMD kernels parallelized across cores via Rayon.
  - **CubeCL Multi-Backend GPU (optional feature)**: Portable GPU compute kernels (`wgpu`, Vulkan, Metal, CUDA, HIP, CPU) supporting `Dual`, `TdClm`, `T1`, and `T2` optimizer modes plus `luminamoon.nn` ops.
  - **Triton AOT / JIT**: 266 compiled GPU ELF64 binaries (14 kernels across NVIDIA CUDA `sm_75..sm_121` and AMD ROCm `gfx908`, `gfx90a`, `gfx942`, `gfx950`, `gfx1100`, `gfx1103`, `gfx1151`, `gfx1200`, `gfx1201`, `gfx1250`) plus Python Triton JIT kernels.
  - **Scalar Core**: Portable Rust reference fallback for other targets.
- **Framework Integration**:
  - **NumPy 2.x**: Direct buffer access via the Python buffer protocol and `__array_interface__`.
  - **PyTorch**: Standard `torch.optim.Optimizer` interface with FSDP collective synchronization and optional FP16/BF16 master weights.
- **Runtime Compatibility**: Built with CPython Stable ABI (`abi3` and `abi3t`), supporting Python 3.10 through 3.15+ including free-threaded execution (PEP 703).

## Architecture & Dispatch

The runtime dispatcher selects the execution backend based on tensor device, memory size, and available hardware:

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

    TritonJIT & Eager & TritonAOT & CubeCL & SIMD & Scalar --> Math["CLM, TD-CLM & Triangle Family (T1/T2) Update (Math v2.0.0)"]
```

## Workspace Crate Structure

```text
optimizer/
├── Cargo.toml
├── src/
│   ├── lib.rs              # Rust crate entry point
│   ├── optimizer.rs        # Rust LuminaVOptimizer struct and batch step dispatch
│   └── python_ffi/         # Python-Rust FFI bridge (mod.rs, config_parser.rs, cubecl_ffi.rs, extract.rs, ra_ffi.rs, ra_bwd_ffi.rs, ra_ext_ffi.rs, worker.rs)
├── crates/
│   ├── luminav-core/       # Mathematical formulas, MurmurHash3-style + 3D Weyl-Kronecker PRNG, and state structs
│   ├── luminav-simd/       # AVX-512, AVX2, and ARM64 NEON explicit SIMD intrinsics
│   ├── luminav-cubecl/     # Portable CubeCL GPU compute backend (wgpu, vulkan, metal, cuda, hip, cpu)
│   ├── luminav-triton-aot/ # Triton AOT runner (266 ELF64 binaries) for CUDA and ROCm HIP
│   └── luminav-dispatch/   # Hardware capability detection and routing
├── tests/                  # Standalone NumPy and PyTorch verification tests
└── tools/                  # Triton AOT compiler scripts
```

## Installation & Build

### From Wheel (PyPI)

```bash
pip install luminamoon
```

### From Source (Maturin)

```bash
git clone https://github.com/cloverx-id/luminamoon.git
cd luminamoon
pip install "maturin>=1.15,<2.0"
maturin develop --release
```

### Optional Dependencies

```bash
# PyTorch integration
pip install "luminamoon[torch]"

# Triton GPU acceleration (CUDA / ROCm)
pip install "luminamoon[gpu]"

# All optional extras (NumPy + PyTorch + Triton GPU + Apache Arrow & Polars)
pip install "luminamoon[all]"
```

## Quickstart

### Standalone NumPy (No PyTorch Required)

```python
import numpy as np
from luminamoon import LuminaV

w = np.random.randn(64, 10).astype(np.float32)
b = np.zeros(10, dtype=np.float32)

optimizer = LuminaV(
    [w, b],
    lr=1e-2,
    betas=(0.9, 0.999),
    weight_decay=1e-2,
    buffer=2,  # 2 = Dual-Buffer CLM, 1 = Single-Buffer TD-CLM
)

grad_w = np.random.randn(64, 10).astype(np.float32)
grad_b = np.random.randn(10).astype(np.float32)

optimizer.step(grads=[grad_w, grad_b])
```

### PyTorch Integration

```python
import torch
import torch.nn as nn
from luminamoon import LuminaV

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = nn.Sequential(
    nn.Linear(128, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = LuminaV(
    model.parameters(),
    lr=3e-4,
    betas=(0.9, 0.999),
    weight_decay=8e-2,
    buffer=2,
    bound=True,
    bound_type="coordinate",  # Element-wise bounding ("coordinate") or per-tensor L2 norm ("radial")
    cautious=False,           # Default since v2.1.0; set True for opt-in sign-aligned masking
    fuse_tensors=False,       # Coalesce parameter groups into contiguous 1D buckets (memory locality)
    bucket_cap_mb=500.0,      # Maximum chunk allocation size in MB
    prewarm_jit=True,         # Pre-compile Triton JIT kernels at initialization
)

inputs = torch.randn(64, 128, device=device)
targets = torch.randint(0, 10, (64,), device=device)

optimizer.zero_grad()
loss = criterion(model(inputs), targets)
loss.backward()
optimizer.step()
```

> **Note on `torch.float16` (`FP16`) Training**: While LuminaV (`v2.0.0`) protects its internal 16-bit optimizer states from underflow using Bitwise-BF16 state promotion (8-bit exponent), the forward pass and `loss.backward()` across external model layers run outside the optimizer boundary. When training language models (Transformers/LLMs) or image/vision models (ViT, CNN, Diffusion) in `torch.float16` (5-bit exponent), enable `torch.amp.GradScaler` so layer-to-layer gradients do not underflow to `0.0` or overflow during `loss.backward()` before reaching `optimizer.step()`. (`torch.bfloat16` already has an 8-bit exponent across the model graph and does not require `GradScaler`).

## Hardware Verification

To inspect detected hardware backends and active dispatch targets:

```python
from luminamoon import LuminaV

print(LuminaV.detect_hardware())
```

## Documentation & Dependency Notes

- **[Developer Modular Documentation (`docs/optimize/README.md`)](../docs/optimize/README.md)**
- **[User Documentation (`docs/en/README.md`)](../docs/en/README.md)**
- **[Workspace Dependency Compatibility Notes (`docs/dependencies/`)](../docs/dependencies/README.md)**

## Running Tests

```bash
# Lint workspace
cargo clippy --workspace --all-targets -- -D warnings

# Rust workspace unit and parity tests
cargo test --workspace

# Python API and parity tests
pytest -q tests/test_optimizer_api.py tests/test_optimizer_parity.py

# Standalone NumPy test
python optimizer/tests/test_standalone_numpy.py

# PyTorch integration test
python optimizer/tests/test_end_to_end_training.py
```

## References

- **Convex Norm Bounds & Lookahead**: S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004 (Sec. 2.1.4, Sec. 3.1.5, App. A.1.2–A.1.3); T. Dozat, "Incorporating Nesterov momentum into Adam," *ICLR Workshop*, pp. 1–4, 2016; M. R. Zhang *et al.*, "Lookahead optimizer: k steps forward, 1 step back," *NeurIPS*, 2019.
- **Gradient-Momentum Residual Variance, Variance Reduction & Decoupled Weight Decay**: J. Zhuang *et al.*, "AdaBelief optimizer: Adapting stepsizes by the belief in observed gradients," *NeurIPS*, 2020; S. Taniguchi *et al.*, "ADOPT: Modified Adam can converge with any β₂ with the optimal rate," *NeurIPS*, 2024; W. Jiang *et al.*, "Adaptive variance reduction for stochastic optimization under weaker assumptions," *NeurIPS*, 2024; I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," *ICLR*, 2019.
- **Cautious Alignment, CWD, Update Bounds & Distributed FSDP**: K. Liang *et al.*, "Cautious optimizers: Improving training with one line of code," *ICLR*, 2026; L. Chen *et al.*, "Cautious weight decay," *ICLR*, 2026 (`arXiv:2510.12402`); A. Brock *et al.*, "High-performance large-scale image recognition without normalization," *ICML*, 2021; T. Dao *et al.*, "FlashAttention: Fast and memory-efficient exact attention with IO-awareness," *NeurIPS*, 2022; Y. Zhao *et al.*, "PyTorch FSDP: Experiences on scaling fully sharded data parallel," *PVLDB*, 2023; W. Liang *et al.*, "TorchTitan: One-stop PyTorch native solution for production ready LLM pretraining," *ICLR*, 2025.
- **Stochastic Rounding & Low-Precision States**: S. Gupta *et al.*, "Deep learning with limited numerical precision," *ICML*, 2015; P. Zamirai *et al.*, "Revisiting BFloat16 training," *arXiv:2010.06192*, 2021; X. Chen *et al.*, "Symbolic discovery of optimization algorithms," *NeurIPS*, 2023; T. Yu *et al.*, "COLLAGE: Light-weight low-precision strategy for LLM training," *ICML*, 2024; K. Ozkara *et al.*, "Stochastic rounding for LLM training: Theory and practice," *AISTATS* (PMLR 258), 2025; M. Nikdan *et al.*, "ECO: Quantized training without full-precision master weights," *ICML* (PMLR 306), 2026; K. Topollai and A. E. Choromanska, "Understanding quantization of optimizer states in LLM pre-training: Dynamics of state staleness and effectiveness of state resets," *EMNLP*, 2026.
- **Minimax Rational Tanh & Spatial Hashing Attributions**: Eigen `generic_fast_tanh_float` (G. Guennebaud & P. Gonnet, MPL-2.0) / LLVM-MLIR `TanhApproximation` (Apache-2.0 with LLVM Exception) for degree-(13, 6) minimax rational `tanh` coefficients; A. Appleby, MurmurHash3 `fmix32` finalizer (public domain; modified first multiplier `0x85EB5A6B`; see [NOTICE](../NOTICE)).

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../LICENSE) for details.
