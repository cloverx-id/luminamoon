# Migration Guide & CLI Reference

Concise upgrade notes for moving from **Lumina Moon `1.x`** to **API 2.0 (`v2.0.0+`)** and from **`v2.0.x`** to **`v2.1.0`**, alongside the full command-line reference for the `luminamoon` CLI.

---

## 1. Upgrading Across `1.x` and `2.x`

Starting with `v2.0.0`, `LuminaV` uses a single math specification (`LuminaV.MATH_VERSION == "2.0.0"`) and typed string and boolean arguments. Passing removed `1.x` arguments raises an explicit `TypeError` or `ValueError` with the direct replacement.

### 1.1 Removed & Unsupported `LuminaV(...)` Keyword Arguments

| Removed / Unsupported in `v2.0.0` | Replacement in `v2.0.0` |
| :--- | :--- |
| `version=...` / `spec=...` | Remove the argument; `LuminaV` always runs math `v2.0.0` (`LuminaV.MATH_VERSION` / `LuminaV.get_math_version()`). |
| `centered_defect=...` | Removed (v1.5.4+); gradient-momentum residuals are computed locally per coordinate. |
| `alpha_ss=...` | Removed (v1.5.3+); tune `lam` (default `0.3`) for single-buffer modes. |
| `deterministic=True` *(never a `LuminaV` constructor argument)* | Set `seed=<int>` (default `1337`) for deterministic stochastic rounding, plus `torch.use_deterministic_algorithms(True)` if deterministic GPU reductions are also needed. |

### 1.2 Replaced Legacy Parameter Values

| Parameter | Legacy `1.x` Value | `v2.0.0` Value |
| :--- | :--- | :--- |
| `buffer` | `"single"`, `"tdclm"`, `"td-clm"`, `"1"` | `buffer=1` (int) |
| `buffer` | `"dual"`, `"clm"`, `"2"` | `buffer=2` (int) |
| `buffer` | `"td-t1"`, `"t1-clm"`, `"triangle1"`, `"tdclm-t1"` | `buffer="t1"` |
| `buffer` | `"td-t2"`, `"t2-clm"`, `"triangle2"`, `"clm-t2"` | `buffer="t2"` |
| `bound` | `0` / `1` / `"true"` / `"false"` | `bound=False` / `bound=True` (bool) |
| `bound_type` | `"none"` / `0` | `bound=False` |
| `bound_type` | `1` / `2` | `bound_type="radial"` / `bound_type="coordinate"` |
| `master_weights` | `False` / `"off"` / `0` | `master_weights="none"` |
| `master_weights` | `"hybrid"` / `"half"` / `1` | `master_weights="semi"` |
| `master_weights` | `True` / `"fp32"` / `2` | `master_weights="full"` |
| `execution` | `"foreach"` / `0` | `execution="auto"` |
| `execution` | `1` / `"single"` / `2` | `execution="triton"` / `execution="eager"` |
| `execution` | `"vulkan"` / `3` / `6` | `execution="cubecl"` |
| `execution` | `4` / `"scalar_core"` / `5` | `execution="simd"` / `execution="scalar"` |

### 1.3 Removed Attributes & Relocated Optimizer Submodules

- **Version switcher APIs removed:** `LuminaV.set_version`, `list_versions`, `get_capabilities`, `ALGORITHM_MATH`, `ALGORITHM_SPEC`, and `luminamoon.optimizer.version.{SUPPORTED_VERSIONS, HybridVersionMethod, ModularVersionResolver, get_active_optimizer_class}` were removed. Use `LuminaV.MATH_VERSION`, `LuminaV.get_math_version()`, and `LuminaV.detect_hardware()`.
- **Relocated submodules:**
  - `luminamoon.optimizer.gpu_backend` &rarr; `luminamoon.optimizer.backends.gpu`
  - `luminamoon.optimizer.fsdp_sync` &rarr; `luminamoon.optimizer.backends.fsdp`
  - `luminamoon.optimizer.numpy_backend` &rarr; `luminamoon.optimizer.backends.numpy_backend`
  - `luminamoon.optimizer.triton_kernels` &rarr; `luminamoon.optimizer.backends.triton`

### 1.4 Upgrading from `v2.0.x` to `v2.1.0`

- **Default `cautious` changed from `True` to `False` in `LuminaV`**: On large-vocabulary language model pretraining, full-update cautious masking can discard useful momentum on sparse embedding rows and amplify noisy gradient components. Starting in `v2.1.0`, `cautious` defaults to `False` across Python (`DEFAULT_CAUTIOUS = False`), Rust (`LuminaVConfig::default()`), and the PyO3 config parser. With default `bound_type="coordinate"`, setting `cautious=False` also disables `needs_ema_sync`, running an elementwise single-pass update with zero global reductions, zero EMA lag, and zero statistics `all_reduce` under FSDP2. To keep `v2.0.x` behavior, pass `cautious=True` explicitly. Note that precompiled `luminav-triton-aot` binaries target `cautious=True`, so runs with `cautious=False` automatically route to Triton JIT, CubeCL, or CPU SIMD without error.
- **Practical `lam` and `tau` ranges**: Defaults remain `lam=0.3` and `tau=0.8`. When tuning `buffer=1`, `buffer="t1"`, or `buffer="t2"`, start within `lam` in `[0.1, 0.3]` (`0.1` on smooth/regular schedules, `0.3` on heavily augmented or noisy workloads). For high-LR language model pretraining with `buffer=2`, `tau` in `[2.0, 3.0]` is a useful opt-in setting (note: raising `lr` alongside `tau` also scales effective decoupled weight decay `lr * weight_decay` unless `weight_decay` is scaled down proportionally).
- **New opt-in modules in `luminamoon.experimental`**: Added `DynamicRaErf` / `ra_erf`, `LuminaVExperimentalV21` (testing `cautious="momentum"`, decoupled `beta2_state`, bounded `eco_feedback`, and configurable pure-FP16 `fp16_b_safe_*`), and `AdaptiveQualityFilter` (Velox Sec. 4.3.1 / 4.5.1), alongside one-way production reuse in `LuminaVHybridSpectralExperimental`, `LuminaVL1Experimental`, and `luminav-experimental`.

---

## 2. `luminamoon` CLI Reference

The `luminamoon` package installs a command-line tool (also runnable as `python -m luminamoon`) for offline API lookups, live backend diagnostics, and opt-in GPU dependency setup.

### 2.1 Core Commands

```bash
# Print full API, parameter, default-value, and hardware report
luminamoon --help

# Print a specific topic without probing live hardware
luminamoon --topic=optimizer --no-hardware
luminamoon --topic=nn --no-hardware
luminamoon --topic=data --no-hardware
luminamoon --topic=migration --no-hardware
luminamoon --topic=hardware

# Save reference output to a UTF-8 file silently
luminamoon --topic=all --output=luminamoon_ref.txt --quiet --no-hardware

# Print package version and LuminaV MATH_VERSION
luminamoon --version
```

### 2.2 `doctor` — Live Backend Probe & Micro-Benchmark

Verify which compute backends (Triton AOT/JIT, CubeCL, Rust CPU SIMD, PyTorch eager) are active on your machine and optionally benchmark tail step latency:

```bash
# Live probe across all backends
luminamoon doctor

# Include short tail-step backend benchmark
luminamoon doctor --benchmark --steps 7 --measure-last 2
```

### 2.3 `setup` — Opt-In Backend Dependency Helper

Inspect or install OS-aware GPU/backend extras (`triton` on Linux vs `triton-windows` on Windows, `gpu`, or `cubecl` build instructions):

```bash
# Preview resolved install command without modifying your environment
luminamoon setup triton --dry-run
luminamoon setup gpu --dry-run
luminamoon setup cubecl --dry-run

# Run installation non-interactively
luminamoon setup triton --yes
```

### 2.4 Equivalent Python Interactive Helpers

```python
import luminamoon as lm

lm.help("optimizer", include_hardware=False)
lm.help("migration", output="migration_notes.txt", print_out=False)
lm.LuminaV.help(output="luminav_params.txt")
```

### 2.5 CLI Flags Summary

| Flag / Subcommand | Description |
| :--- | :--- |
| `-h`, `--help` | Show API, parameter, and default-value documentation. |
| `-t`, `--topic TOPIC` | One of `all`, `optimizer`, `luminav`, `nn`, `data`, `migration`, `hardware`. |
| `-o`, `--output FILE` | Write documentation or version output to a UTF-8 file. |
| `-q`, `--quiet` | Suppress stdout printing when `--output` is set. |
| `--no-hardware` | Skip live hardware capability probing (cannot be combined with `--topic=hardware`). |
| `-V`, `--version` | Print package version and `LuminaV` `MATH_VERSION`. |
| `doctor [--benchmark] [--steps N] [--measure-last M]` | Probe all runtime backends and optionally run a short tail benchmark. |
| `setup {triton,gpu,cubecl} [--dry-run] [-y/--yes]` | Print or run OS-aware backend setup commands. |
