# LSE-Methodology: Lumina Moon Standard Evaluation Methodology (v2.0.0)

This directory holds the algorithm-agnostic evaluation standard [**`eval/LSE_Methodology.pdf`**](LSE_Methodology.pdf) and the live implementation/execution status for **Loomy 2 (`luminamoon`)**. Keeping the methodology PDF separate from repository test status lets the standard stay stable while empirical coverage grows step by step.

## Live Verification Status in `luminamoon`

### Already Implemented & Tested (`Active` / `Experimental`)
- **`P1.1` & `P1.5` (Formal & Math — `eval/modules/smt.py`, `eval/modules/math_verification.py`)**: 28 negated Z3 SMT queries (`Q1–Q20`, `SMT-BV1–BV5`, `SMT-FP1–FP3`), SymPy limits/continuity (`S1–S3`), `200k`-sample SR TOST (`S4`), and `M=500` sub-ULP drift (`S5`).
- **`P2.1–P2.3`, `P2.5` (`S-B1–S-B5`), `P2.6` (Numerical & Synthetic)**: `float64` `gradcheck`, ULP/multi-layer drift, synthetic diagnostic surfaces (`benchmarks_2d.py`, `stochastic.py`), and hyperparameter sweeps (`hyperparam_sweeps.py`, `ablation_sweep.py`).
- **`P3.1`, `P3.2`, `P3.3` (`Tier D2`, `Tier D3a`)**: Single-pass vs two-pass parity (`parity_check.py`), `72`-config checkpoint roundtrip (`checkpoint_test.py`), in-backward hooks, multi-process CPU `gloo` (`Tier D2`), and single-GPU `nccl` (`Tier D3a`).
- **`P4.1–P4.3` (Neural Layers & Kernels)**: Tail masking on non-power-of-2 shapes, determinism checks, `torch.compile(fullgraph=True)`, and CUDA Graph replay safety.
- **`P5.4–P5.6` (Data Engine & Lossless Codec)**: Shard resume rollback, Arrow C-Data Interface PyCapsule export, and bit-exact 65,536-pattern 16-bit codec roundtrip.
- **`P6.1–P6.3` (Runtime, AOT & Security)**: CUDA (`sm_75..sm_121`) / ROCm (`gfx908..gfx1250`) resolver routing, SHA-256 verification of 182 bundled ELF64 AOT kernels, `default = []` feature-gate isolation, memory soak, and zero-leakage checks.
- **`P8` Harness Verification (`eval/v_eval_suite.py`)**: Vision backbone wiring, module-aware parameter grouping (`split_parameter_groups`), and CI contender smoke checks (`--verify-architecture`).
- **`P9.1–P9.3` (Opt-In `Experimental` — `--features experimental`)**: Low-bit state parity (`fp8_packed16`, `mix_fp8_fp4`, `fp4_packed8`), `PrecisionWrapper` $3 \times 3$ dtype matrix, and Python/Rust experimental FFI parity.
- **`P10` (Release Regression Gate)**: 4-gate local/CI checks (`cargo test --workspace`, `pytest tests/ optimizer/tests/`, `python -m eval`, and numerical boundary tests).

### Specified / Not Yet Implemented (`v2.0.0 Spec`)
- **`P1.2–P1.4`**: Extended Z3 SMT queries for neural layers (`SMT-N1–N6`), data engine (`SMT-D1–D3`), and low-bit experimental (`SMT-E1–E4`).
- **`P2.4` & `P2.5` (`S-B6–S-B8`)**: Automated Lipschitz/spectral/rank-1 bias harness and rotated quadratic, Beale/Himmelblau, and heavy-tailed Student-$`t`$ diagnostic surfaces.

### Large-Scale / Multi-GPU Procedures Not Yet Executed (`Procedure`)
- **`P3.3` (`Tier D1`, `Tier D3b`)**: Optional `FakeProcessGroup` tier (`D1`) and multi-GPU ($\ge 2$ physical GPUs) NCCL collective/VRAM-balance runs (`D3b`).
- **`P4.4`**: Hardware-counter Roofline profiling ($B _ {\text{DRAM}}$ vs $B _ {\text{alg}}$) across target GPUs.
- **`P5.1–P5.3`**: Full streaming multi-domain deduplication/packing runs (`DATA-1–DATA-6`), `SMHasher`, `PractRand`, and `TestU01 (BigCrush)` external test harnesses.
- **`P7.1–P7.3`**: Multi-seed language modeling screening (`P7.1`), Standard `68M–350M` (`P7.2`), and Extended `350M–4B+` (`P7.3`) pretraining runs.
- **`P8.1–P8.7`**: Multi-seed computer vision pretraining and transfer runs (Core Subset `P8.1, P8.4, P8.7` and Full Matrix `P8.1–P8.7`).
- **`P9.4`**: Scale-level low-bit factual/rare-entity retention evaluation on `P7.3`.

## Executable Modules in `eval/`

| File | Protocol | Role |
| :--- | :--- | :--- |
| [`LSE_Methodology.pdf`](LSE_Methodology.pdf) | `P1–P10` | Full 18-page algorithm-agnostic evaluation standard (`v2.0.0`). |
| [`run_all.py`](run_all.py) | `P1–P3`, `P8` | Main CLI runner (`python -m eval`). |
| [`modules/smt.py`](modules/smt.py) | `P1.1` | 28 negated Z3 SMT queries (`Q1–Q20`, `SMT-BV1–BV5`, `SMT-FP1–FP3`). |
| [`modules/math_verification.py`](modules/math_verification.py) | `P1.5` | SymPy limits/continuity checks, `200k`-sample SR TOST (`S4`), and `M=500` sub-ULP drift (`S5`). |
| [`modules/benchmarks_2d.py`](modules/benchmarks_2d.py), [`modules/stochastic.py`](modules/stochastic.py) | `P2.5` | Diagnostic synthetic surfaces (`S-B1–S-B5`) and sweep helpers (`lambda_sweep.py`, `hyperparam_sweeps.py`, `ablation_sweep.py`). |
| [`modules/parity_check.py`](modules/parity_check.py), [`modules/checkpoint_test.py`](modules/checkpoint_test.py) | `P3.1–P3.2` | Single-pass vs two-pass parity and `72`-config `state_dict` resumption. |
| [`v_eval_suite.py`](v_eval_suite.py), [`modules/v_eval.py`](modules/v_eval.py), [`modules/v_eval_optimizers.py`](modules/v_eval_optimizers.py) | `P8` | Vision evaluation runner, backbone factories, and module-aware parameter-group splitting. |
| [`stage1_smt_and_precision.py`](stage1_smt_and_precision.py) | `P1–P3` | Compatibility wrapper delegating to `eval.run_all.run_all()`. |

## Run Local Verification

```bash
# Run formal Z3 SMT, symbolic math, SR TOST/sub-ULP, 2D diagnostics, parity, and vision harness checks
python -m eval

# Run Rust workspace tests
cargo test --workspace -q

# Run Python core, neural layer, data engine, distributed (gloo), and experimental tests
pytest tests/ optimizer/tests/ -q

# Verify vision backbones and parameter-group wiring
python eval/v_eval_suite.py --verify-architecture
```
