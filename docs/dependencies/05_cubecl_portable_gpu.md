# 5. Portable GPU Compute (`cubecl`)

## 5.1 Workspace Dependency Version
- **`cubecl`**: `0.11.4` (`default-features = false, features = ["std"]`, optional crate dependency in `optimizer/crates/luminav-cubecl/Cargo.toml`)

---

## 5.2 Design Role in Lumina Moon

In `v2.0.0`, `luminav-cubecl` replaced the legacy `ash` / GLSL / SPIR-V Vulkan crate (`luminav-vulkan`) to share one set of portable GPU kernels across vendors without maintaining separate shader toolchains:

- **Single Rust Kernel Source**: Optimizer steps (`Dual`, `TdClm`, `T1`, `T2`) and five `luminamoon.nn` ops (`RaNorm`, `ra_tanh`, `ra_swiglu`, `ra_glu`, `ra_softmax`) are written once as CubeCL Rust kernels and compiled for `wgpu`, `vulkan`, `metal`, `cuda`, `hip`, or `cpu` depending on enabled Cargo features.
- **Optional Compilation**: Default workspace builds omit `cubecl` to keep wheel sizes compact and build times fast on CPU-only or Triton-only environments.
- **Runtime Safety Guards**: `optimizer/crates/luminav-cubecl/src/engine_nn.rs` validates affine `weight`/`bias` buffer lengths against the feature dimension `D` and checks `MAX_GRID_X = 65_535` before kernel launch so oversized grids fall back instead of truncating dispatch ranges.

---

## 5.3 Available Features & When to Enable CubeCL

| Feature Flag (`luminav-cubecl`) | Target Runtime | Notes |
| :--- | :--- | :--- |
| `wgpu` / `vulkan` / `metal` | Cross-vendor GPUs (Vulkan on Linux/Windows, Metal on macOS) | Recommended when running GPU acceleration without NVIDIA CUDA or AMD ROCm Triton drivers. |
| `cuda` / `hip` | NVIDIA CUDA / AMD ROCm via CubeCL | Alternative to Triton AOT/JIT; most CUDA/ROCm users should stay on the default Triton path (`execution="auto"`). |
| `cpu` | CubeCL CPU runtime | Useful for kernel parity testing when no GPU is attached. |

### Opt-In Source Build & Verification

Inspect the recommended build command for your OS with the CLI helper before building from source:

```bash
luminamoon setup cubecl --dry-run
```

Verify CubeCL runtime availability from Python after building:

```python
from luminamoon.nn import is_cubecl_available
from luminamoon import LuminaV

print("CubeCL available:", is_cubecl_available())
print(LuminaV.detect_hardware())
```
