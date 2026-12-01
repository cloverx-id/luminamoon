# LSE-Methodology: Lumina Moon Standard Evaluation Methodology (v2.0.0)

This guide is the concise execution index for `eval/` in **Loomy (`luminamoon`)**. For the complete 20-page specification — including hierarchical statistical rules, 0D/1D parameter-grouping rules, numbered evaluation equations, protocol matrices, JSON output schema, primary publisher references, and non-normative reference instantiation — read [**`eval/LSE_Methodology.pdf`**](LSE_Methodology.pdf).

> **Verification Scope**: Protocols distinguish **Active** checks (executed locally, in CI, or on single-GPU L4), **v2.0.0 Spec** contracts (formal invariants or extended diagnostic harnesses specified for implementation), **Procedure** entries (standardized multi-GPU or large-scale protocols not claimed as published results until executed), and **Experimental** checks (opt-in `luminamoon.experimental`, `default = []`).

## Protocol Index (`P1–P10`)

| Protocol | Target Scope | Status | PDF Reference |
| :--- | :--- | :--- | :--- |
| **`P1`** | Z3 SMT invariants (`P1.1–P1.4`), SymPy calculus, SR TOST & sub-ULP drift (`P1.5`: `S1–S5`) | `Active` (`P1.1`, `P1.5`) / `v2.0.0 Spec` (`P1.2–P1.4`) | Ch. 3, App. A |
| **`P2`** | `float64` `gradcheck`, ULP & composition drift, Lipschitz/spectral/rank-1 bias, surfaces (`S-B1–S-B8`) | `Active` (`S-B1–S-B5`) / `v2.0.0 Spec` (`S-B6–S-B8`) | Ch. 4 |
| **`P3`** | `luminamoon.optimizer` parity, `72`-config roundtrip, in-backward hooks, 3-tier distributed (`fake` / `gloo` / `nccl`) | `Active` (`D2`, `D3a`) / `Procedure` (`D1`, `D3b`) | Ch. 5 |
| **`P4`** | `luminamoon.nn` tail masking, determinism, `torch.compile(fullgraph=True)`, roofline efficiency | `Active` (`P4.1–P4.3`) / `Procedure` (`P4.4`) | Ch. 6 |
| **`P5`** | `luminamoon.data` dedup/packing (`DATA-1–DATA-6`), rollback, Arrow PyCapsule, SMHasher/PractRand, lossless codec | `Active` (`P5.4–P5.6`) / `Procedure` (`P5.1–P5.3`) | Ch. 7 |
| **`P6`** | CUDA (`sm_75..sm_121`) / ROCm (`gfx908..gfx1250`) routing, AOT SHA-256, `default = []` isolation, soak & privacy | `Active` | Ch. 8 |
| **`P7`** | Language modeling (`P7.1` screening `REJ-1–REJ-3`, `P7.2` Standard `68M–350M`, `P7.3` Extended `350M–4B+`) | `Procedure` | Ch. 9 |
| **`P8`** | Computer vision pretraining (`P8.1–P8.5`) and transfer learning (`P8.6–P8.7`) | `Procedure` | Ch. 10 |
| **`P9`** | Isolated `luminamoon.experimental` low-bit optimizers, `PrecisionWrapper`, and AVX-512 FFI | `Experimental` | Ch. 11, App. E |
| **`P10`** | 4-gate release regression and numerical boundary checks | `Active` | Ch. 12 |

## Executable Modules in `eval/`

| File | Protocol | Role |
| :--- | :--- | :--- |
| [`LSE_Methodology.pdf`](LSE_Methodology.pdf) | `P1–P10` | Full 20-page technical methodology handbook (`v2.0.0`). |
| [`run_all.py`](run_all.py) | `P1–P3`, `P8` | Main CLI runner (`python -m eval`). |
| [`modules/smt.py`](modules/smt.py) | `P1.1` | 28 negated Z3 SMT queries (`Q1–Q20`, `SMT-BV1–BV5`, `SMT-FP1–FP3`). |
| [`modules/math_verification.py`](modules/math_verification.py) | `P1.5` | SymPy limits/continuity checks, `200k`-sample SR TOST (`S4`), and `M=500` sub-ULP drift (`S5`). |
| [`modules/benchmarks_2d.py`](modules/benchmarks_2d.py), [`modules/stochastic.py`](modules/stochastic.py) | `P2.5` | Diagnostic synthetic surfaces (`S-B1–S-B5`) and sweep helpers (`lambda_sweep.py`, `hyperparam_sweeps.py`, `ablation_sweep.py`). |
| [`modules/parity_audit.py`](modules/parity_audit.py), [`modules/checkpoint_test.py`](modules/checkpoint_test.py) | `P3.1–P3.2` | Single-pass vs two-pass parity and `72`-config `state_dict` resumption. |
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
