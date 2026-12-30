# Theoretical References & Architectural Positioning

This document explains how `luminamoon` (`v2.1.4`, LuminaV Math `v2.0.0`) differs from prior implementations across `luminamoon.nn`, `luminamoon.optimizer`, and `luminamoon.data`, maps each component to its mathematical basis and primary literature, and records current scope and limitations. For the rationale behind public API names and deprecations, see [08. Naming & Attribution](../docs/en/08_naming_and_attribution.md).

---

## 1. Architectural Positioning & Differences from Prior Work

Modern LLM training stacks face four coupled bottlenecks documented in 2024–2026 literature:

1. **Asymmetric GPU hardware scaling**: On NVIDIA Blackwell B200 relative to Hopper H100, FP16/BF16 Tensor Core throughput more than doubles (`2.25 PFLOPS` vs. `1 PFLOPS`), while shared-memory bandwidth and multi-function exponential units (`MUFU` / `MUFU.EX2`) scale far more slowly—causing shared-memory traffic and exponential evaluations to exceed MMA compute by `25–60%` in attention workloads (Zadouri et al., MLSys 2026, Section 1 & 3).
2. **Large-vocabulary loss memory**: Materializing the `[B * N, V]` cross-entropy logit matrix can account for up to `90%` of training memory on large-vocabulary models (Wijmans et al., ICLR 2025).
3. **Half-precision optimizer state overhead and rounding drift**: Standard AdamW stores two FP32 moments alongside FP32 master weights, while naive FP16/BF16 updates stall under round-to-nearest truncation or lose accuracy under quantization or low-rank compression.
4. **Fragmented offline data preparation**: Heuristic filtering, exact/fuzzy deduplication, and non-truncating document packing (Penedo et al., NeurIPS 2024; Ding et al., ICML 2024) are typically split across disconnected batch jobs that lack resumable byte/token crash recovery.

Most prior methods address one layer in isolation while keeping standard exponential or square-root primitives everywhere else. Lumina Moon (`2.x` series, currently `v2.1.4`) instead explores **algebraic, low-precision co-design across layers, optimization, and data streaming**, focusing on fixed rational operators, atomic-free kernels, and bounded memory layouts.

### Summary of Architectural Differences

| Pillar | Prior Approaches | What Lumina Moon `2.x` Implements | Documented Scope & Trade-offs |
| :--- | :--- | :--- | :--- |
| **1. Rational `Ra*` Primitives (`luminamoon.nn`)** | `FlashAttention-4` emulates `exp` on FMA units; `DyT` / `Derf` drop scale invariance and tune $\alpha_0$; adaptive rationals (`PAU` / Tang & Townsend, ICML 2026) interact with normalization; `Saratchandran et al.` use unnormalized $\frac{1}{\sqrt{N}}x^3$; `AdaSplash` runs 3-iteration Halley-bisection. | Uses **fixed-shape / single-anchor** rational kernels across norm (`RaNorm`, scale-homogeneous as $\epsilon \to 0$, no `sqrt`), FFNs (`RaSwiGLU`/`RaGLU`, no `exp`), norm-free `DynamicRaTanh`, and attention (`ra_softmax`, **0-iteration closed-form compact support** $\Delta _ {ij} \ge 16$). Preserves non-negativity, row normalization, and deterministic Frobenius bound without trainable rational polynomial coefficients. | `ra_attention` skips fully zero $V$ tiles in forward; an opt-in forward-to-backward `block_mask` exists (`return_block_mask=False` by default) because per-tile branching slows dense backward passes. Comparative training benchmarks against external baselines are not published in this release. |
| **2. Triangle-Bounded Optimizer (`LuminaV`)** | `8-bit Adam` uses block quantization; `GaLore` uses periodic SVD; `Cautious Optimizers` run a 2-pass reduction; `CWD` is studied standalone on AdamW/Lion/Muon; standard SR uses single-stream PRNGs or FP32 states. | **`TD-CLM` / `T1` / `T2`** cut state memory by 50% algebraically via a triangle-inequality upper-bound denominator plus $L_1$ residual damping $\lambda \lvert g_t - m _ {t-1} \rvert$ (`T1` drops `tanh` and `sqrt` in its step update and default coordinate bound). Combines reduction-free elementwise single-pass updates (default `cautious=False` + `coordinate` in `v2.1.0`), opt-in lagged **1-pass EMA scaling** ($t > 1$), **CWD**, **RTV**, **RPM**, `bound_floor`, **3-salt Weyl-Kronecker SR**, **Bitwise-BF16 state in `float16`**, and **FSDP2 / HSDP** coalesced sync. | When `cautious=True` or `bound_type="radial"`, lagged EMA introduces a 1-step lag for $t > 1$ (step $t=1$ runs a 2-pass init). In `T2`/`buffer=2` BF16 with high $\beta_2$, $v_t$ remains subject to low-precision stalling (periodic $v_t$ resets and bounded `ECO`-style error feedback are not enabled in production `LuminaV`; opt-in prototypes exist in `luminamoon.experimental`). Comparative empirical training benchmarks against external optimizers are outside the scope of this documentation. |
| **3. cuBLAS Loss & 3-Tier MoE** | `Cut Cross-Entropy` (`CCE`, ICLR 2025) fuses projection and LSE in custom Triton/CUDA SRAM kernels (`24 GB -> 1 MB`); `MegaBlocks` uses block-sparse grouped GEMMs; `DeepSeekMoE` pairs routed and shared experts. | Uses **Adaptive 400 MiB Chunked LCE** (cuBLAS `torch.mm` into a reusable `<= 400 MiB` chunk buffer + Triton online LSE, 0 `atomic_add`). `RaMoE` uses packed 3D weights, on-device `counts`, and 3-tier grouped GEMM dispatch. | Materializes a bounded `<= 400 MiB` native `BF16`/`FP16` chunk buffer rather than an SRAM-only projection. `torch._grouped_mm` activates only on `sm_90+` (PyTorch `>= 2.7`) with 8-element alignment. |
| **4. Streaming Data Engine** | `FineWeb` runs offline cluster stages; `Best-Fit Packing` (ICML 2024) packs offline corpus batches; `Umbra`/`Velox` 16B `StringView` lives in SQL engines. | Unifies SIMD cleaning, Shannon/trigram filtering, `XXH3-128` dedup, Densified One-Permutation Hashing MinHash LSH (Shrivastava, ICML 2017; Broder, 1997), PII masking, 16B Arrow `Utf8View` PyCapsule `LuneString`, and streaming Best-Fit `SequencePacker` behind one `DataPipeline` with **atomic commit-boundary crash/resume** (`emitted_above`, `is_final`, $O(\Delta)$ WAL, 256B Ping-Pong `LMDL v2`). | Streaming Best-Fit Packing operates over a bounded lookahead window (`pack_window`, default `64`) rather than a global full-corpus sort, trading bin optimality for bounded RAM and online resumability. |

### Scope & Honest Limitations

To keep all documentation grounded in implemented code and formulas:

- **Empirical Benchmark Scope**: Formal comparative training benchmarks, throughput measurements, and large-scale ablation results against external baselines are not yet published in this documentation. Statements here describe the implemented mathematical definitions, algebraic properties, memory layouts, and architectural differences neutrally without claiming empirical superiority over prior methods.
- **Formal vs. Empirical Scope**: The 28 Z3 SMT solver queries in `eval/` verify boundedness, non-division-by-zero, and algebraic invariants of `LuminaV` update formulas over real/floating-point abstractions; they do not constitute a general non-convex convergence proof across arbitrary data distributions.
- **Hardware Coverage**: Pre-compiled Triton AOT binaries currently ship **266 ELF64 kernels** across **19 targets** (`19 × 14`): 9 NVIDIA (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_103`, `sm_120`, `sm_121`) and 10 AMD (`gfx908`, `gfx90a`, `gfx942`, `gfx950`, `gfx1100`, `gfx1103`, `gfx1151`, `gfx1200`, `gfx1201`, `gfx1250`). Newer targets requiring newer toolchains (such as `sm_107` and `sm_110`) fall back to Triton JIT, CubeCL, or CPU SIMD until added in future AOT builds.

---

## 2. Component Mapping

### A. Neural Network Components (`luminamoon.nn`)

| Component | Mathematical Basis | Primary Literature |
| :--- | :--- | :--- |
| **`RaNorm`**, **`DynamicRaTanh`** | Square-root-free, single-reciprocal mean-free $L_1$-norm token normalization without the Gaussian $C _ {L_1} = \sqrt{\pi/2}$ factor; optional normalization-free pointwise `DynamicRaTanh` ($\gamma\,\mathrm{RaTanh}(\alpha x + s; b) + \beta$) | Hoffer et al. (NeurIPS 2018)<br>Wu et al. (IEEE TNNLS 2019)<br>Zhang & Sennrich (NeurIPS 2019)<br>Zhu et al. (CVPR 2025 / DyT)<br>Chen et al. (CVPR 2026 / Derf) |
| **`L1BatchNorm2d`** *(alias: `RaBatchNorm2d`, deprecated)* | Cross-batch Mean Absolute Deviation (MAD) 2D batch normalization with batch-mean centering and `Conv2d` parameter folding | Wu et al. (IEEE TNNLS 2019, Alg. 1)<br>Hoffer et al. (NeurIPS 2018) |
| **`RaTanh`**, `ra_tanh` | Fixed-shape / single-anchor $C^2$-smooth algebraic rational hyperbolic tangent with strictly positive denominator $b(b+\lvert x\rvert)+x^2 > 0$ and $\mathcal{O}(1/\lvert x\rvert^3)$ gradient tail | Boullé et al. (NeurIPS 2020)<br>Molina et al. (ICLR 2020)<br>Tang & Townsend (ICML 2026) |
| **`RaGELU`**, `ra_gelu` | Rational Gaussian Error Linear Unit $0.5 x (1 + \mathrm{RaTanh}(\sqrt{2/\pi}\,x))$ avoiding `erf` and $\tanh$ evaluations | Boullé et al. (NeurIPS 2020)<br>Kim et al. (ICML 2021 / I-BERT)<br>Tang & Townsend (ICML 2026) |
| **`RaSwiGLU`**, `ra_swiglu`, **`RaGLU`**, `ra_glu`, `pos_ra_gate` | Rational gated linear unit MLP blocks: `RaSwiGLU` (`(gate * pos_ra_gate(gate; b)) * up`, cancellation-free forward/backward) without per-element `exp()`, and hard-bounded `RaGLU` (`RaTanh(gate; b) * up`) | Dauphin et al. (ICML 2017)<br>Shazeer (arXiv 2020)<br>Tang & Townsend (ICML 2026) |
| **`ra_softmax`** | Shift-invariant Cayley-Padé rational softmax with exact compact support ($\phi _ {\text{Ra}}(\Delta _ {ij}) \equiv 0$ for $\Delta _ {ij} \ge 16$) and closed-form analytical derivative, preserving probability axioms and bounded Frobenius norm without $\exp$ | Prieto et al. (ICLR 2025)<br>Saratchandran et al. (arXiv 2024/2026)<br>Kim et al. (ICML 2021 / I-BERT)<br>Gonçalves et al. (ICML 2025 / AdaSplash) |
| **`RaAttention`**, `ra_attention` | Fused tiled multi-head and grouped-query attention (`num_kv_heads`) using `ra_softmax` compact-support locality with 2-pass SRAM tiling and block skipping, optional `RaNorm` query-key normalization (`qk_norm=True`), and additive or boolean attention masking | Dao et al. (NeurIPS 2022)<br>Shah et al. (NeurIPS 2024 / FlashAttention-3)<br>Zadouri et al. (MLSys 2026 / FlashAttention-4)<br>Ainslie et al. (EMNLP 2023 / GQA)<br>Dehghani et al. (ICML 2023 / QK-Norm)<br>Duan et al. (NeurIPS 2024)<br>Su et al. (Neurocomputing 2024 / RoFormer) |
| **`LinearCrossEntropy`**, `linear_cross_entropy` | Adaptive VRAM-budget chunked linear projection (`400 MiB` native `BF16`/`FP16` `z_buf` via cuBLAS + Triton online LSE, 0 `atomic_add`) avoiding full `[B * N, V]` logit tensor materialization, with FP16 underflow protection and optional `save_logits` | Dao et al. (NeurIPS 2022)<br>Wijmans et al. (ICLR 2025 / CCE comparison) |
| **`RaMoE`**, `permute_tokens_by_expert` | Mixture-of-Experts layer using `ra_softmax` routing, packed 3D weights with 3-tier grouped GEMM (`ra_swiglu`, `ra_glu`), optional shared experts (`num_shared_experts`), optional `router_logit_bound`, zero-sync on-device `counts`, and contiguous token permutation | Dauphin et al. (ICML 2017)<br>Gale et al. (MLSys 2023 / MegaBlocks)<br>Dai et al. (ACL 2024 / DeepSeekMoE)<br>Wang et al. (arXiv 2024 / ALF-LB)<br>Prieto et al. (ICLR 2025) |
| **`QRoPE`**, **`LatentKVAttention`**, **`ReversibleDKDStack`**, **`OrthogonalHub`**, **`CausalMemoryTap`** | PyTorch position ($\mathrm{Spin}(4)$ double-quaternion rotary embedding), low-rank KV latent attention with SRAM distance-decay bias, volume-preserving reversible Drift-Kick-Drift blocks, $\mathrm{SO}(H)$ Cayley prefix hub, and two-tier causal slot memory | Su et al. (Neurocomputing 2024 / RoFormer)<br>Tillet et al. (MAPL 2019 / Triton)<br>Dao et al. (NeurIPS 2022 / FlashAttention) |

---

### B. Optimizer Components (`luminamoon.optimizer.LuminaV`)

| Mechanism & Mode | Configuration Parameter | Mathematical Basis | Primary Literature |
| :--- | :--- | :--- | :--- |
| **TD-CLM Mode** | `buffer=1` | Single-buffer Triangle-Damped CLM combining the triangle-inequality upper bound $\lvert w_1 m _ {t-1} + w_2 g_t \rvert \le w_1\lvert m _ {t-1}\rvert + w_2\lvert g_t\rvert$ with $L_1$ gradient-momentum residual damping $\lambda \lvert d_t \rvert$ ($d_t = g_t - m _ {t-1}$, $\lambda^* \approx 0.30$) | Boyd & Vandenberghe (2004)<br>Dozat (ICLR Workshop 2016 / Nadam)<br>Zhang et al. (NeurIPS 2019, contrast)<br>Zhuang et al. (NeurIPS 2020)<br>Jiang et al. (NeurIPS 2024 / Ada-STORM, contrast)<br>Dettmers et al. (ICLR 2022, contrast)<br>Zhao et al. (ICML 2024 / GaLore, contrast) |
| **Buffer T (`T1` / `T2`)** | `buffer="T1"`, `buffer="T2"` | `tanh`-free triangle-inequality upper-bound denominators ($\lvert w_1 m _ {t-1} + w_2 g_t \rvert \le w_1\lvert m _ {t-1}\rvert + w_2\lvert g_t\rvert < \mathcal{E}_t$) removing $\tanh$ and square roots in `T1` (`buffer="T1"`, step update and default coordinate bound) and removing $\tanh$ across step updates and rational update bounds in `T2` (`buffer="T2"`) | Boyd & Vandenberghe (2004)<br>Chen et al. (NeurIPS 2023 / Lion, single-buffer contrast) |
| **Dual-Buffer CLM** | `buffer=2` | Two-buffer one-step convex lookahead momentum with gradient-momentum residual variance tracking $d_t^{(\text{B2})} = g_t - m_t$ and degree-(13, 6) minimax rational $\tanh$ projection (`tanh_minimax_f32`, LLVM/MLIR / Eigen coefficients) | Dozat (ICLR Workshop 2016 / Nadam)<br>Zhang et al. (NeurIPS 2019, contrast)<br>Zhuang et al. (NeurIPS 2020 / AdaBelief)<br>Taniguchi et al. (NeurIPS 2024 / ADOPT, variance normalization contrast) |
| **Rotational Pre-Conditioned Momentum (RPM)** | `momentum_type="rpm"` | Opt-in pairwise $\mathrm{SO}(2)$ Cayley rotation on adjacent momentum coordinates $(m _ {2k}, m _ {2k+1})$ toward $(g _ {2k}, g _ {2k+1})$ with zero extra state buffers and no `sin`/`cos`/`sqrt` | Classical $\mathrm{SO}(2)$ Cayley transform (`luminav-core/src/math.rs`) |
| **Cautious Updates (Opt-In)** | `cautious=True` (default `False` since `v2.1.0`) | Sign-aligned gradient-momentum masking and adaptive alignment scaling | Liang et al. (ICLR 2026) |
| **Fused Single-Pass & Triton Kernels** | `fused_single_pass=True` | Reduction-free elementwise single-pass update (default `cautious=False` + `coordinate`), or lagged-EMA single-pass kernel when `cautious=True` / `bound_type="radial"` | Tillet et al. (MAPL 2019 / Triton)<br>Dao et al. (NeurIPS 2022 / IO-aware kernel fusion motivation) |
| **Bitwise Stochastic Rounding** | `stochastic_rounding=True` | Deterministic, unbiased bitwise stochastic rounding (zero-mean rounding error in expectation over the random seed) using 32-bit MurmurHash3-style (`fmix32` variant, `0x85EB5A6B`) spatial hashing with 3D Weyl-Kronecker step offsets (`WEYL_C_PHI`, `WEYL_C_SQRT2`, `WEYL_C_SQRT3`), unsigned logical shifts, and independent salts (`seed_p`, `seed_m`, `seed_v`), plus Bitwise-BF16 state encoding inside `float16` containers (`master_weights="none"` or `"semi"`) without FP32 state buffers | Appleby (MurmurHash3, Public Domain)<br>Gupta et al. (ICML 2015)<br>Zamirai et al. (arXiv 2021)<br>Yu et al. (ICML 2024 / COLLAGE, contrast)<br>Ozkara et al. (AISTATS 2025)<br>Topollai & Choromanska (EMNLP 2026)<br>Nikdan et al. (ICML 2026 / ECO, contrast) |
| **Decoupled & Cautious Weight Decay** | `weight_decay > 0`, `cautious_weight_decay` | Decoupled parameter shrinkage, optionally gated to coordinates where `step_val * param >= 0` (CWD) | Loshchilov & Hutter (ICLR 2019 / AdamW)<br>Chen et al. (ICLR 2026 / CWD) |
| **Rational-Tempered Variance (RTV)** | `variance_type="rtv"`, `variance_temper=3.0` | Outlier-damped 2-buffer residual variance update ($t > 1$) relative to $\max(\sigma _ {\text{prev}}, \lvert m _ {\text{prev}}\rvert)$ | Zhuang et al. (NeurIPS 2020 / AdaBelief) |
| **Rational Update Bounds** | `bound=True`, `bound_type="coordinate"` or `"radial"`, `bound_floor=1e-2` | Element-wise (`"coordinate"`, with configurable floor $f$) or per-tensor $L_2$-norm (`"radial"`) smooth relative update bounding | Brock et al. (ICML 2021 / AGC)<br>You et al. (ICLR 2020 / LAMB) |
| **Distributed FSDP1 / FSDP2 / HSDP Sync** | `fsdp_sync=True` | Coalesced shard-dimension `all_reduce` over `DTensor` / `DeviceMesh` keeping DCP-safe `DTensor` optimizer states | Zhao et al. (PVLDB 2023 / PyTorch FSDP)<br>Liang et al. (ICLR 2025 / TorchTitan) |

---

### C. Data Engine Components (`luminamoon.data`)

| Component | Configuration / Class | Mathematical & Systems Basis | Primary Literature |
| :--- | :--- | :--- | :--- |
| **Streaming Pipeline & Document Packing** | `DataPipeline`, `SequencePacker`, `TokenBatch` | Multi-source mixing, rank sharding, document-isolated streaming Best-Fit / Concat / Pad / Continue packing, and atomic commit-boundary resumable checkpointing | Ding et al. (ICML 2024 / Best-Fit Packing)<br>Penedo et al. (NeurIPS 2024 / FineWeb) |
| **Quality Filtering & SIMD Cleaning** | `FusedPipeline`, `TextCleaner`, `QualityFilter` | Parallel Rayon text normalization (`AVX-512BW` / `AVX2` / `NEON` SIMD) and heuristic Shannon character entropy, trigram repetition, and symbol-ratio filtering | Penedo et al. (NeurIPS 2024 / FineWeb) |
| **Two-Stage & Fuzzy Deduplication** | `StreamDeduplicator`, `MinHashDeduplicator` | Exact 128-bit `XXH3-128` SwissTable deduplication with $O(\Delta)$ `LMWL v2` WAL (`LMWP v2` in Python fallback) and $O(L + P)$ Densified One-Permutation Hashing MinHash LSH with parallel per-band buckets (shingling resemblance from Broder; optimal densification from Shrivastava) | Broder (SEQUENCES 1997)<br>Shrivastava (ICML 2017)<br>Penedo et al. (NeurIPS 2024 / FineWeb) |
| **Columnar `LuneString` & Checkpoints** | `LuneString` *(deprecated alias: `StringTensor`)*, `StateTracker`, `StreamCoordinate`, `ResumablePipeline` | 16-byte Arrow `Utf8View`-aligned `StringView16` (12B inline / 4B prefix) + PyCapsule export, and 256-byte `LMDL v2` Dual-Slot Ping-Pong (`Slot A` / `Slot B`) CRC32 checkpoints | Neumann & Freitag (CIDR 2020 / Umbra)<br>Pedreira et al. (PVLDB 2022 / Velox)<br>Penedo et al. (NeurIPS 2024 / FineWeb) |

---

## 3. Detailed Comparison with Literature

### 3.1 Normalization: Mean-Free L1-Norm Layers

*Components: `RaNorm`, `L1BatchNorm2d` · Compared works: Hoffer et al. (2018), Wu et al. (2019), Zhang & Sennrich (2019), Zhu et al. (2025), Chen et al. (2026 / Derf).*

- **Literature Baseline**:
    - **Hoffer et al. (NeurIPS 2018, Sec. 4.1 & 4.3)** studied $L_1$-norm Batch Normalization on ResNets (showing FP16 stability where $L_2$-BN diverges, Fig. 3) and $L_1$ Layer Normalization on WMT14 Transformers, retaining explicit mean subtraction $(x - \mu)$ and the Gaussian half-normal factor $C _ {L_1} = \sqrt{\pi/2} \approx 1.2533$; **Wu et al. (IEEE TNNLS 2019, Sec. IV–V)** studied $L_1$-norm Batch Normalization on CNNs and GANs with explicit mean subtraction, derived $\sqrt{\pi/2}$ theoretically, and explicitly omitted it whenever a learnable scale $\gamma$ is enabled (Alg. 1).
    - **Zhang & Sennrich (NeurIPS 2019, `RMSNorm`)** showed mean-centering is redundant for $L_2$ LayerNorm stability, while keeping the square-root operation $\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}$ and noting $L_1$-norm variants as future work (Sec. 7).
    - **Zhu et al. (CVPR 2025, `DyT`)** and **Chen et al. (CVPR 2026, pp. 27418–27428, `Derf`)** replaced normalization layers with pointwise $\gamma \tanh(\alpha x) + \beta$ and $\gamma\,\mathrm{erf}(\alpha x + s) + \beta$. Both drop token-wise scale invariance, evaluate transcendental functions, and require asymmetric $\alpha_0$ initialization tuning in LLMs (`DyT` Sec. 7.2, Table 9; `Derf` Sec. 6, p. 27424).
- **Lumina Moon Design**:
    - `RaNorm` combines the mean-free property of `RMSNorm` with $L_1$ geometry, dropping both mean subtraction $\mu$ and the Gaussian constant $C _ {L_1} = \sqrt{\pi/2}$:

      $\displaystyle \mu _ {|x|} = \frac{1}{d} \sum _ {i=1}^d |x_i|$

      $\displaystyle \mathrm{RaNorm}(x) = \frac{x}{\mu _ {|x|} + \epsilon} \odot \gamma + \beta$

    - Preserves positive scale homogeneity in the $\epsilon \to 0$ limit ($\mathrm{RaNorm}(c x) \to \mathrm{RaNorm}(x)$ for $c > 0$ when $\mu _ {|x|} \gg \epsilon$) without `MUFU.RSQ` or $\tanh$ / $\mathrm{erf}$ instructions, directly realizing the $L_1$-norm direction noted by Zhang & Sennrich (2019, Sec. 7) while avoiding the per-block $\alpha_0$ tuning of `DyT`/`Derf`. Its Triton backward uses a 2-stage atomic-free reduction (`_ra_norm_bwd_kernel` -> `_ra_norm_bwd_reduce_kernel`). For pointwise bounded activations without reductions, `RaTanh` replaces $\tanh$ with a pole-free rational form.
    - `L1BatchNorm2d` (previously `RaBatchNorm2d`, retained as a deprecated alias until `2.5.0`) implements cross-batch Mean Absolute Deviation (MAD) with batch-mean centering (matching Wu et al. 2019, Alg. 1) and provides `fold_into_conv(conv)` to fold running statistics directly into preceding `Conv2d` weights and biases for inference:

      $\displaystyle \mu_B = \frac{1}{m} \sum _ {i=1}^m x_i, \quad \mathrm{MAD} _ B = \frac{1}{m} \sum _ {i=1}^m |x_i - \mu_B|, \quad y = \frac{x - \mu_B}{\mathrm{MAD} _ B + \epsilon} \odot \gamma + \beta$

### 3.2 Rational Activations and Normalization

*Components: `RaTanh`, `RaGELU`, `RaSwiGLU`, `RaGLU` · Compared works: Boullé et al. (2020), Molina et al. (2020), Kim et al. (2021), Tang & Townsend (2026).*

- **Literature Baseline**:
    - **Boullé et al. (NeurIPS 2020)** showed unconstrained trainable rational activations $P(x)/Q(x)$ (type $(3, 2)$) can develop real poles if denominator roots cross the real axis.
    - **Molina et al. (ICLR 2020, `PAU`)** excluded real poles via $Q(x) = 1 + \lvert\sum _ {j=1}^{r_Q} b_j x^j\rvert \ge 1$, which introduces non-smooth $C^0$ kinks at every root of $\sum b_j x^j = 0$ and higher backward cost (Boullé et al., 2020, Sec. 2).
    - **Tang & Townsend (ICML 2026, `arXiv:2602.12390`, Sec. 4.5 p. 5 & App. D p. 31)** showed two conditioning pathologies specific to **adaptive** (trainable-coefficient) rational activations coupled with normalization (`BatchNorm`, `LayerNorm`, `GroupNorm`): learned affine scales $(\gamma, \beta)$ can be absorbed into $(a_i, b_j)$ causing non-identifiability, and data-dependent statistics amplify coefficient gradient noise.
    - **Kim et al. (ICML 2021, `I-BERT`, Sec. 3.4, Eq. 8–9 & Alg. 2)** clipped the integer-only `erf` argument $x/\sqrt{2}$ to $[-1.769, 1.769]$ (corresponding to GELU input $[-2.502, 2.502]$), yielding identically zero derivative for `I-ERF` in both tails and zero gradient for `i-GELU` in the negative saturation tail (slope $1$ in the positive tail).
- **Lumina Moon Design**:
    - `RaTanh` uses a fixed-shape (or single-anchor $b > 0$) algebraic rational formulation:

      $\displaystyle \mathrm{RaTanh}(x; b) = \frac{b (b + |x|) x}{b (b + |x|) + x^2}$

    - Because $\mathrm{RaTanh}'(0) = 1$ and $\mathrm{RaTanh}''(0) = 0$, it is $C^2$-smooth across $x = 0$, keeps a strictly positive denominator $b(b+|x|) + x^2 \ge b^2 > 0$, and retains algebraic $\mathcal{O}(1/|x|^3)$ non-vanishing gradient tails.
    - Because `RaTanh`, `RaGELU`, `RaSwiGLU`, and `RaGLU` do not train free numerator/denominator polynomial coefficients $(a_i, b_j)$, they avoid the adaptive-rational normalization non-identifiability described by Tang & Townsend (2026, Sec. 4.5).
    - In `RaSwiGLU`, `pos_ra_gate` replaces $\mathrm{sigmoid}(z)$ with a $(0, 1)$ rational gate evaluated via a cancellation-free identity ($d = b(b + |z|) + z^2$, $q = \frac{0.5 b^2}{d}$, $\sigma = 1 - q$ for $z \ge 0$ and $\sigma = q$ for $z < 0$):

      $\displaystyle \sigma _ {\text{Rat}}(z; b) = 0.5 \cdot \left(1 + \frac{1}{b}\mathrm{RaTanh}(z; b)\right) \in (0, 1)$

      $\displaystyle \mathrm{RaSwiGLU}(\text{gate}, \text{up}) = \left(\text{gate} \odot \sigma _ {\text{Rat}}(\text{gate}; b)\right) \odot \text{up}$

    - For hard-bounded activation ranges under FP8/INT4 quantization, `RaGLU` applies $\mathrm{RaTanh}(\text{gate}; b) \in (-b, b)$ directly so hidden outputs stay bounded linearly by $b \lVert W _ {\text{up}}(x)\rVert _ \infty$.

### 3.3 Compact-Support Rational Softmax and Attention

*Components: `ra_softmax`, `ra_attention`, `RaAttention` · Compared works: Prieto et al. (2025), Saratchandran et al. (2024/2026), Kim et al. (2021), Duan et al. (2024), Gonçalves et al. (2025), Shah et al. (2024), Zadouri et al. (2026), Yang et al. (2024).*

- **Literature Baseline**:
    - **Prieto et al. (ICLR 2025, Sec. 3.3 & App. G)** proposed piecewise `StableMax` for classification cross-entropy (`StCE`), which is not shift-invariant ($\mathrm{StableMax}(x + c) \ne \mathrm{StableMax}(x)$), has a dense $\mathcal{O}(1/|x|)$ tail without compact support, and trails standard softmax on GPT-2 WikiText-103 (App. G, Table 1).
    - **Saratchandran et al. (arXiv:2410.18613v3, 2024/2026, Sec. 4, Theorems 4.1, 4.2, 4.4 and Corollaries 4.3, 4.5, p. 4; Remark 4.6 & Sec. 5, p. 5)** proved $\|\mathrm{softmax}(A)\| _ F \le \sqrt{N}$ and $\|\nabla \mathrm{softmax}(A)\| _ F \le 2\sqrt{N}$, and proposed scaled monomials $\phi(x) = \frac{1}{\sqrt{N}}x^p$ (evaluated with $\frac{1}{k}x^3$ in Sec. 5) that control the Frobenius norm only *in expectation* under i.i.d. Gaussian assumptions while dropping non-negativity, row normalization, and sparsity.
    - **Kim et al. (ICML 2021, `I-BERT`, Sec. 3.5)** approximated $\exp(\tilde{x})$ with a quadratic polynomial and integer bit-shifts, keeping dense non-zero tails across all tokens.
    - **Duan et al. (NeurIPS 2024 MATH-AI)** showed via `ABS`/`ABC` that suppressing distant tokens improves arithmetic length generalization over standard softmax.
    - **Gonçalves et al. (ICML 2025, `AdaSplash`, `arXiv:2502.12082v2`, Sec. 3, p. 4)** cut $\alpha$-entmax root-finding from `23` standard bisection iterations to `3` hybrid Halley-bisection iterations (`~15x` faster than Torch bisection), yet still requires iterative on-chip threshold solving ($\tau_i$) and fractional powers $1/(\alpha-1)$.
    - **Shah et al. (NeurIPS 2024, `FlashAttention-3`)** introduced Hopper warp-specialized GEMM–softmax pipelining and Hadamard incoherent FP8 attention, while **Zadouri et al. (MLSys 2026, `arXiv:2603.05451`, `FlashAttention-4`, p. 2)** quantified *asymmetric hardware scaling* on NVIDIA Blackwell B200 (`2.25 PFLOPS` vs. H100 `1 PFLOPS` for FP16/BF16), showing shared-memory traffic and exponential evaluations (`MUFU.EX2`) exceed MMA compute by `25–60%` in attention and mitigating it by emulating `2^x` on FMA pipelines.
    - **Yang et al. (ICML 2024, `GLA`)** explored data-dependent forget gates for sub-quadratic linear attention.
- **Lumina Moon Design**:
    - `ra_softmax` uses a shift-invariant Cayley-Padé rational kernel with **0-iteration closed-form compact support** and analytical autograd:

      $\displaystyle M_i = \max_m S _ {im}, \quad \Delta _ {ij} = M_i - S _ {ij} \ge 0, \quad u _ {ij} = \Delta _ {ij} \cdot \text{scale}$

      $\displaystyle \phi _ {\text{Ra}}(\Delta _ {ij}) = \left(\frac{\max(0, 1 - u _ {ij})}{1 + u _ {ij}}\right)^8$

      $\displaystyle \mathrm{RaSoftmax}(S) _ {ij} = \frac{\phi _ {\text{Ra}}(\Delta _ {ij})}{\sum _ k \phi _ {\text{Ra}}(\Delta _ {ik})}, \qquad \frac{\partial \phi _ {\text{Ra}}}{\partial u _ {ij}} = -\frac{16}{1 - u _ {ij}^2} \phi _ {\text{Ra}}(\Delta _ {ij})\,\mathbb{I}(u _ {ij} < 1)$

    - Unlike Saratchandran et al.'s $\frac{1}{\sqrt{N}}x^p$, `ra_softmax` preserves non-negativity ($\phi _ {\text{Ra}} \ge 0$), row normalization ($\sum_j p _ {ij} = 1$), and shift invariance, providing the deterministic Frobenius norm bound $\|\mathrm{RaSoftmax}(S)\| _ F \le \sqrt{N}$ for every finite matrix $S \in \mathbb{R}^{N \times N}$ without distributional assumptions.
    - Matches the Maclaurin expansion of $\exp(-\Delta)$ to second order ($\phi _ {\text{Ra}}(\Delta) = 1 - \Delta + \frac{1}{2}\Delta^2 - \mathcal{O}(\Delta^3)$ for $\text{scale} = 1/16$), while enforcing exact compact support $\phi _ {\text{Ra}}(\Delta _ {ij}) \equiv 0$ for $\Delta _ {ij} \ge 16$ in 0 iterations. `RaAttention` and `ra_attention` use 2-pass Triton SRAM tiling without materializing $[B, H, N, N]$, skipping $V$ tiles when $\min u \ge 1$ and using an atomic-free 2-stage backward (`bwd_dq` -> `bwd_dkdv`).

### 3.4 Chunked Cross-Entropy Loss and Sparse MoE

*Components: `LinearCrossEntropy`, `RaMoE` · Compared works: Wijmans et al. (2025), Gale et al. (2023), Dai et al. (2024), Wang et al. (2024).*

- **Literature Baseline**:
    - **Wijmans et al. (ICLR 2025 Oral, `Cut Cross-Entropy`, `arXiv:2411.09009v2`, pp. 1–3, Sec. 5.3)** showed cross-entropy logits consume up to `90%` of training memory on large-vocabulary LLMs (`24 GB` to `1 MB` on Gemma 2 2B) using custom Triton/CUDA SRAM kernels, while noting that standard CCE degrades pretraining perplexity due to gradient filtering and global BF16 summation unless switched to `CCE-Kahan-FullC` (`~2x` memory and runtime, Sec. 5.3).
    - **Gale et al. (MLSys 2023, `MegaBlocks`)** formulated sparse MoE as block-sparse grouped matrix multiplications avoiding token dropping (`~20x` faster than sequential per-expert loops at 128 experts, App. A).
    - **Dai et al. (ACL 2024, `DeepSeekMoE`)** combined fine-grained routed experts with always-active shared experts; **Wang et al. (`arXiv:2408.15664`, 2024)** further replaced auxiliary load-balancing loss with dynamic per-expert routing biases to avoid gradient interference.
- **Lumina Moon Design**:
    - Lumina Moon uses **Adaptive VRAM-Budget Chunked LCE** (`_CUDA_TARGET_Z_BYTES = 400 MiB`, chunk size rounded to multiples of `256` in `[512, 4096]`): `BF16`/`FP16` `torch.mm` (cuBLAS Tensor Cores) into a reusable `z_buf` paired with Triton online LSE and an FP32-accumulated, atomic-free in-place backward pass (zero `atomic_add` and zero gradient filtering). This bounds peak logit memory to `<= 400 MiB` without materializing the full `[B * N, V]` tensor, avoiding gradient filtering and global BF16 atomic summation without requiring Kahan-compensated SRAM kernels (Wijmans et al., 2025, Sec. 5.3).
    - `RaMoE` avoids the sequential per-expert loop bottleneck (`~20x` slower at 128 experts in MegaBlocks App. A) by storing packed 3D expert tensors (`w_gate_up [E, D, 2H]`, `w_down [E, H, D_out]`), keeping `counts` on-device (zero GPU-to-CPU sync), supporting optional `num_shared_experts` (DeepSeekMoE) and `router_logit_bound`, and dispatching across 3 tiers (`sm_90+` `torch._grouped_mm` -> persistent Triton `triton_grouped_gemm` with fused in-kernel gather (`HAS_GATHER`, no separate permuted buffer) and fused packed activation -> `torch.mm` fallback).

### 3.5 LuminaV Optimizer: CLM, TD-CLM, and Buffer T (`T1` / `T2`)

*Components: `LuminaV` (`buffer=2`, `1`, `"T1"`, `"T2"`) · Compared works: Boyd & Vandenberghe (2004), Dozat (2016), Zhang et al. (2019), Zhuang et al. (2020), Taniguchi et al. (2024), Jiang et al. (2024), Liang et al. (2026), Chen et al. (2026), Dettmers et al. (2022), Zhao et al. (2024), Yu et al. (2024), Ozkara et al. (2025), Topollai & Choromanska (2026), Nikdan et al. (2026), Zhao et al. (2023), Liang et al. (2025 / TorchTitan).*

- **Literature Baseline**:
    - **Nadam** (Dozat, ICLR Workshop 2016) computes a one-step Nesterov lookahead numerator normalized against raw second-moment gradients $g_t^2$; **Lookahead** (Zhang et al., NeurIPS 2019) maintains separate slow weights synced every $k$ steps.
    - **AdaBelief** (Zhuang et al., NeurIPS 2020) tracks gradient-momentum residual variance $(g_t - m_t)^2$ (noting in App. E that its Gaussian prior degrades under heavy-tailed gradients); **ADOPT** (Taniguchi et al., NeurIPS 2024) decorrelates raw gradient squares via $\max(\sqrt{v _ {t-1}}, \epsilon)$; **Ada-STORM** (Jiang et al., NeurIPS 2024) analyzes adaptive variance reduction from gradient differences.
    - **Cautious Optimizers & CWD**: Liang et al. (ICLR 2026) apply alignment masking $\mathbb{I}(u _ t \odot g _ t > 0)$ with a two-pass global mask-mean rescaling; Chen et al. (ICLR 2026, `arXiv:2510.12402v2`, Sec. 3, p. 4) introduce Cautious Weight Decay, $\mathbf{x} _ {t+1} = \mathbf{x} _ t - \eta _ t (\mathbf{u} _ t + \lambda \mathbb{I}(\mathbf{u} _ t \odot \mathbf{x} _ t \ge \mathbf{0}) \odot \mathbf{x} _ t)$, preserving unbiased stationary points ($\nabla f(\mathbf{x}^\star) = \mathbf{0}$) with sliding-mode dynamics toward smaller parameter magnitudes.
    - **Memory-efficient & low-precision states**: 8-bit Adam (Dettmers et al., ICLR 2022) and GaLore (Zhao et al., ICML 2024) compress optimizer states via block quantization or SVD, while Lion (Chen et al., NeurIPS 2023) cuts state memory to a single momentum buffer using sign updates. COLLAGE (Yu et al., ICML 2024) avoids FP32 master weights via multi-component floating-point (MCF) expansions, while Ozkara et al. (AISTATS 2025) study stochastic rounding (Gupta et al., 2015; Zamirai et al., 2021, who show in App. D.3 Fig. 12 that `float16` collapses even with SR/Kahan). Topollai & Choromanska (EMNLP 2026, Sec. 3 & App. A.8) show that at $\beta_2 = 0.999$, low-precision second-moment $v_t$ states stall heavily in BF16 (`94.6%` nearest rounding / `82.5%` SR, compared to `2.6%` at $\beta_2 = 0.95$ under Proposition 3.3) while first-moment $m_t$ states stall far less, and Nikdan et al. (ICML 2026, PMLR v306, pp. 93212–93231, `ECO`) address master-weight removal drift via momentum error-feedback (`9 B/p` total static with FP8 `1 B/p` weights + FP32 moments, and down to `6 B/p` total static with 8-bit momentum in Sec. 4.7, Tables 4–5).
    - **Distributed training**: PyTorch FSDP (Zhao et al., PVLDB 2023, Sec. 7.2.1) notes optimizer co-design for norm-dependent updates under sharding as an open problem, while TorchTitan (Liang et al., ICLR 2025, `arXiv:2410.06511v3`, pp. 4, 16) advances FSDP2 dim-0 `DTensor` sharding, communication-free DCP state dicts, and 2D `DeviceMesh` HSDP.
- **Lumina Moon Design**:
    - **One-Step Convex Lookahead (`buffer=2`) & RTV**: Replaces separate Lookahead slow weights with an in-place one-step convex lookahead numerator $\tilde{m}_t = \beta_1^2 m _ {t-1} + (1 - \beta_1^2) g_t$, normalized by gradient-momentum residual variance $d_t^{(\text{B2})} = g_t - m_t$ and projected into $(-1, 1)$ via a degree-(13, 6) minimax rational $\tanh$ approximation (`tanh_minimax_f32`, adapted from LLVM/MLIR `TanhApproximation` with coefficients originating from Eigen `generic_fast_tanh_float`; see `NOTICE`). Optional **Rational-Tempered Variance (`variance_type="rtv"`)** smoothly caps $|d_t|$ against an adaptive reference scale $s _ {\text{ref}} = \max(\sigma _ {\text{prev}}, |m _ {\text{prev}}|)$ before squaring into $v_t$ ($t > 1$), mitigating heavy-tailed gradient spikes where AdaBelief's Gaussian prior breaks down (Zhuang et al., 2020, App. E).
    - **Triangle-Damped CLM (`buffer=1` / TD-CLM)**: Uses the convexity of the scalar absolute-value norm—following directly from the triangle inequality and homogeneity on convex combinations, $|w_1 m _ {t-1} + w_2 g_t| \le w_1 |m _ {t-1}| + w_2 |g_t|$ for $w_1, w_2 \ge 0, w_1 + w_2 = 1$ (Boyd & Vandenberghe, 2004, Sec. 2.1.4 p. 24, Sec. 3.1.5 p. 73, App. A.1.2–A.1.3 pp. 634–635)—as an algebraic upper-bound denominator plus an $L_1$ residual damping penalty $\lambda |d_t|$ ($\lambda^* \approx 0.30$) over $d_t = g_t - m _ {t-1}$ (formerly termed Triangle-Defect CLM in `v2.0.0`). Because $|\tilde{m}_t| \le w_1 |m _ {t-1}| + w_2 |g_t| < \mathcal{E}_t$, the step direction stays strictly in $(-1, 1)$ without $\tanh$ in the step direction or a $v_t$ buffer (update bounding still uses degree-(13, 6) minimax rational $\tanh$, unlike `T1`), cutting optimizer state memory by 50%. Eliminating $v_t$ algebraically also avoids the BF16 second-moment stalling regime analyzed by Topollai & Choromanska (EMNLP 2026, Sec. 3 & App. A.8), keeping only the far less stall-prone first-moment state $m_t$.
    - **Buffer T (`buffer="T1"`, `buffer="T2"`)**: Uses the same triangle-inequality upper bound $|w_1 m _ {t-1} + w_2 g_t| \le w_1 |m _ {t-1}| + w_2 |g_t| < \mathcal{E}_t$ (Boyd & Vandenberghe, 2004, Sec. 3.1.5) together with `tanh`-free rational update bounds ($p _ {\text{init}, i}$ is the parameter coordinate, $s_i = s _ {t, i}$ is the scaled update coordinate before bounding, and $f = \mathrm{bound} _ {\text{floor}}$, default $10^{-2}$). `T1` drops both $\tanh$ and square roots in its step update and default coordinate bound; `T2` adds $0.5\lambda|d_t| + 0.5\lambda\sigma_t \ge 0$ to the upper-bound denominator while dropping $\tanh$ and removing the square root from $b_i$:

      $\displaystyle \tilde{m} _ t = w_1 m _ {t-1} + w_2 g_t, \quad w_1 = \beta_1^2, \quad w_2 = 1 - \beta_1^2, \quad d_t = g_t - m _ {t-1}$

      $\displaystyle \sigma _ t^{(\text{T2})} = \sqrt{\frac{\max(v_t, 0)}{\max(1 - \beta_2^t, 10^{-15})}}, \qquad \mathcal{E} _ t^{(\text{T2})} = w_1 |m _ {t-1}| + w_2 |g_t| + 0.5\lambda |d_t| + 0.5\lambda \sigma _ t^{(\text{T2})} + \epsilon _ {\text{eff}}$

      $\displaystyle u_t^{(\text{T2})} = \frac{\tilde{m} _ t}{\mathcal{E} _ t^{(\text{T2})}} \in (-1, 1)$

      $\displaystyle b_i = \mathrm{bound} _ {\text{ratio}} \cdot (\lvert p _ {\text{init}, i} \rvert + f), \qquad s _ {\text{bounded}, i} = \frac{b_i (b_i + |s_i|) s_i}{b_i (b_i + |s_i|) + s_i^2}$

    - **Fused Single-Pass Pipeline (`fused_single_pass=True`) & FSDP2 Sync (`fsdp_sync=True`)**: With `v2.1.0` defaults (`cautious=False` and `bound_type="coordinate"`), updates run as a reduction-free elementwise single-pass Triton/Rust kernel (Tillet et al., MAPL 2019) from step $t = 1$ with zero EMA lag. When `cautious=True` or `bound_type="radial"` is enabled, it runs a two-pass reduction at $t=1$, then updates weights for $t > 1$ in one pass (motivated by IO-aware kernel fusion principles as in Dao et al., NeurIPS 2022) using lagged FP32 scalar EMAs (`cautious_scale`, `bound_scale` with asymmetric fast-drop on spikes) so the scalar EMAs avoid low-precision stalling. Coalesced shard-dimension `all_reduce` over FSDP2 `DTensor` / 2D HSDP preserves parameter-norm and mask-ratio equivalence across ranks without breaking DCP state dicts, addressing the norm-dependent sharding co-design gap noted in PyTorch FSDP (Zhao et al., PVLDB 2023, Sec. 7.2.1).
    - **3-Salt Stateless SR & Bitwise-BF16 State**: Separates 32-bit MurmurHash3-style (`fmix32` variant, `0x85EB5A6B`, adapted from Appleby's public-domain MurmurHash3) spatial hashing from 3D Weyl-Kronecker low-discrepancy step offsets (`WEYL_C_PHI`, `WEYL_C_SQRT2`, `WEYL_C_SQRT3`) with independent salts (`seed_p`, `seed_m`, `seed_v`), avoiding shared stateful RNG synchronization across distributed ranks (Ozkara et al., 2025, Alg. 1) while targeting lower rounding variance than i.i.d. SR (Ozkara et al., 2025, App. C.2, Fig. 3). For `float16` parameters, storing optimizer states in Bitwise-BF16 layout inside 16-bit containers (`master_weights="none"` or `"semi"`) prevents 5-bit exponent underflow inside the optimizer states (`m`, `v`) without allocating FP32 state buffers (contrasting with raw `float16` state collapse in Zamirai et al., 2021, App. D.3, Fig. 12); external model forward/backward passes in `float16` still require `GradScaler`, and end-to-end pure-FP16 neural training without `GradScaler` is not claimed.

### 3.6 Data Engine: Filtering, Packing, and Checkpoints

*Components: `DataPipeline`, `FusedPipeline`, `SequencePacker`, `LuneString`, `StateTracker` · Compared works: Penedo et al. (2024), Ding et al. (2024), Broder (1997), Shrivastava (2017), Neumann & Freitag (2020), Pedreira et al. (2022).*

- **Literature Baseline**:
    - **Penedo et al. (NeurIPS 2024, `FineWeb`)** showed LLM pretraining quality depends on heuristic document filtering combined with exact and MinHash deduplication, typically executed as multi-stage offline CPU cluster pipelines.
    - **Ding et al. (ICML 2024, `arXiv:2404.10830v2`, p. 1)** introduced *Best-Fit Packing* (via Best-Fit-Decreasing) to eliminate unnecessary document truncations—reporting relative gains on reading comprehension (`+4.7%`), context following (`+16.8%`), and program synthesis (`+9.2%`), while reducing closed-domain hallucination by up to `58.3%`.
    - **Broder (SEQUENCES 1997)** introduced $w$-shingling, Jaccard document resemblance, and min-wise sketches; **Shrivastava (ICML 2017)** introduced optimal densification for One-Permutation Hashing ($O(L + P)$); **Neumann & Freitag (CIDR 2020, `Umbra`)** and **Pedreira et al. (PVLDB 2022, `Velox`)** introduced 16-byte prefix-inlined `StringView` layouts minimizing heap pointer chasing on SIMD CPUs.
- **Lumina Moon Design**:
    - `FusedPipeline` and `DataPipeline` unify SIMD whitespace/newline normalization (`AVX-512BW` / `AVX2` / `NEON`), single-pass ASCII Shannon character entropy and stack-backed streaming trigram-repetition filtering (`QualityFilter`), exact 128-bit `XXH3-128` SwissTable deduplication (`StreamDeduplicator`), Densified One-Permutation Hashing MinHash LSH with parallel per-band buckets (`MinHashDeduplicator`, `data/src/minhash_oph.rs` and `data/src/minhash.rs`), code-safe PII masking (`PIIMasker`), 16-byte Arrow `Utf8View`-aligned `LuneString`, and streaming document-isolated Best-Fit packing (`SequencePacker` + `TokenBatch`).
    - `StateTracker` pairs $O(\Delta)$ append-only `LMWL v2` `.dedup` WAL persistence (with isolated `LMWP v2` magic in the pure-Python `BLAKE2b-128` fallback) with a 256-byte Dual-Slot Ping-Pong `LMDL v2` (`Slot A` / `Slot B`) `.meta` header verified by IEEE 802.3 CRC32 and atomic commit-boundary packing markers (`emitted_above`, `_PackedSegment.is_final`), allowing interrupted streaming runs to resume from the last committed byte, row, and token coordinate.

---

## 4. Citing the Repository & Literature

If you use Loomy 2 (`luminamoon`) in research or engineering projects, you can cite this repository as follows (see [references/bibliography.bib](bibliography.bib) for the full BibTeX database):

```bibtex
@misc{loomy2026,
  author = {Silver Moon and {Lumina Moon contributors}},
  title = {Loomy 2: Low-Precision Numerical Optimization, Neural Network Components, and Data Processing Repository},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/cloverx-id/luminamoon}},
  doi = {10.5281/zenodo.23973325},
  note = {Loomy 2 repository}
}
```
