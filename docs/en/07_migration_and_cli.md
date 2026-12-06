# Migration Guide (1.x to 2.0) & CLI Reference

Concise upgrade checklist for moving from **Lumina Moon `1.x`** to **API 2.0 (`v2.0.0+`)**, alongside the full command-line reference for the `luminamoon` CLI.

---

## 1. Upgrading from `1.x` to `v2.0.0`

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
