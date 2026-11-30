# LSE-Methodology: Lumina Moon Standard Evaluation Methodology (v2.0.0)

This guide is the concise execution index for `eval/` in **Loomy (`luminamoon`)**. For the complete 19-page specification — including statistical rules, numbered evaluation equations, protocol matrices, JSON output schema, and primary references — read [**`eval/LSE_Methodology.pdf`**](LSE_Methodology.pdf).

> **Verification Scope**: Protocols distinguish **Active** checks (run locally, in CI, or on single-GPU L4), **Procedure** entries (standardized multi-GPU or large-scale protocols not claimed as published results until executed), and **Experimental** checks (opt-in `luminamoon.experimental`, `default = []`).

## Protocol Index (`P1–P10`)

| Protocol | Target Scope | Status | PDF Reference |
| :--- | :--- | :--- | :--- |
| **`P1`** | Z3 SMT invariants (`P1.1–P1.4`), SymPy calculus, SR TOST & sub-ULP stagnation (`P1.5`) | `Active` (`P1.1`, `P1.5`) / `v2.0.0 Spec` (`P1.2–P1.4`) | Ch. 3, App. A |
| **`P2`** | `float64` `gradcheck`, ULP & composition drift, Lipschitz/spectral/rank-1 bias, 2D surfaces (`B1–B8`) | `Active` (`B1–B5`) / `v2.0.0 Spec` (`B6–B8`) | Ch. 4 |
| **`P3`** | `luminamoon.optimizer` parity, `72`-config roundtrip, in-backward hooks, 3-tier distributed (`fake` / `gloo` / `nccl`) | `Active` (`D2`, `D3a`) / `Procedure` (`D1`, `D3b`) | Ch. 5 |
| **`P4`** | `luminamoon.nn` tail masking, determinism, `torch.compile(fullgraph=True)`, roofline efficiency | `Active` (`P4.1–P4.3`) / `Procedure` (`P4.4`) | Ch. 6 |
| **`P5`** | `luminamoon.data` sharding, checkpoint/dedup rollback, Arrow PyCapsule, SMHasher/PractRand, `LMZ1` codec | `Active` (`P5.3–P5.6`) / `Procedure` (`P5.1–P5.2`) | Ch. 7 |
| **`P6`** | CUDA (`sm_75..sm_121`) / ROCm (`gfx908..gfx1250`) routing, AOT SHA-256, `default = []` isolation, soak & privacy | `Active` | Ch. 8 |
| **`P7`** | Language modeling (`P7.1` `68M`, `P7.2` `350M–1B`, `P7.3` `4B`) | `Procedure` | Ch. 9 |
| **`P8`** | Computer vision pretraining (`P8.1–P8.5`) and transfer learning (`P8.6–P8.7`) | `Procedure` | Ch. 10 |
| **`P9`** | Isolated `luminamoon.experimental` low-bit optimizers, `PrecisionWrapper`, and AVX-512 FFI | `Experimental` | Ch. 11 |
| **`P10`** | 4-gate release regression and numerical boundary checks | `Active` | Ch. 12 |

## Executable Modules in `eval/`

| File | Protocol | Role |
| :--- | :--- | :--- |
| [`LSE_Methodology.pdf`](LSE_Methodology.pdf) | `P1–P10` | Full 19-page technical methodology handbook (`v2.0.0`). |
| [`run_all.py`](run_all.py) | `P1–P3`, `P8` | Main CLI runner (`python -m eval`). |
| [`modules/smt.py`](modules/smt.py) | `P1.1` | 28 negated Z3 SMT queries (`Q1–Q20`, `B1–B5`, `F1–F3`). |
| [`modules/math_verification.py`](modules/math_verification.py) | `P1.5` | SymPy limits/continuity checks and `200k`-sample SR TOST unbiasedness. |
| [`modules/benchmarks_2d.py`](modules/benchmarks_2d.py), [`modules/stochastic.py`](modules/stochastic.py) | `P2.5` | Diagnostic synthetic surfaces (`B1–B5`) and sweep helpers (`lambda_sweep.py`, `hyperparam_sweeps.py`, `ablation_sweep.py`). |
| [`modules/parity_audit.py`](modules/parity_audit.py), [`modules/checkpoint_test.py`](modules/checkpoint_test.py) | `P3.1` | Single-pass vs two-pass parity and `72`-config `state_dict` resumption. |
| [`v_eval_suite.py`](v_eval_suite.py), [`modules/v_eval.py`](modules/v_eval.py), [`modules/v_eval_optimizers.py`](modules/v_eval_optimizers.py) | `P8` | Vision evaluation runner, backbone factories, and parameter-group splitting. |
| [`stage1_smt_and_precision.py`](stage1_smt_and_precision.py) | `P1–P3` | Compatibility wrapper delegating to `eval.run_all.run_all()`. |

## Run Local Verification

```bash
# Run formal Z3 SMT, symbolic math, 2D diagnostics, parity, and vision harness checks
python -m eval

# Run Rust workspace tests
cargo test --workspace -q

# Run Python core, neural layer, data engine, distributed (gloo), and experimental tests
pytest tests/ optimizer/tests/ -q

# Verify vision backbones and parameter-group wiring
python eval/v_eval_suite.py --verify-architecture
```
