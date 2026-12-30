# 08. Naming & Attribution

Machine learning libraries build directly on decades of published mathematics and systems work. When naming public APIs, two opposite mistakes can confuse readers:

- **Rebranding an identical method**: giving a new name to an algorithm whose formula is identical to an existing paper makes prior work harder to recognize and can look like claiming credit for it.
- **Reusing a standard name for a modified method**: keeping a well-known name when the underlying formula or scaling behavior has changed can silently mislead users who expect the textbook definition.

This page documents how project, package, and API names are chosen across `luminamoon`, where each component comes from in the literature, and why certain names were changed while others remain distinct.

## Two Naming Principles

1. **Use the established scientific name when the math is identical.**
   If a layer or algorithm implements a published formula directly, we use its established name and cite the primary paper. For example, our 2D Mean Absolute Deviation (MAD) batch normalization matches Wu et al. (IEEE TNNLS 2019, Alg. 1 `L1BN`) directly, so its primary name is `L1BatchNorm2d` rather than `RaBatchNorm2d`.

2. **Use a distinct name when the math is deliberately modified.**
   If an implementation alters a published formula in a way that changes its output, scaling factor, or invariants, we choose a distinct name and state the exact difference next to the closest prior work. For example, `RaNorm` is mean-free and divides by $\frac{1}{d}\sum |x_i|$ without $\sqrt{\pi/2}$, so calling it `L1Norm` or `L1LayerNorm` would conflict with both unit-$L_1$ vector normalization ($x / \sum |x_i|$) and Hoffer et al. (2018) mean-centered $L^1$-LayerNorm.

## Project & Package Names

| Name | Role | Origin & Scope |
| :--- | :--- | :--- |
| **`Loomy 2`** | Project umbrella name | Umbrella name for the organization's `2.x` generation covering low-precision numerical optimization, neural network components (including rational primitives), and data processing. `Loomy` is a project name rather than a strict first-letter acronym. |
| **`luminamoon`** | Python package & repository name | Installable PyPI package name (`pip install luminamoon`) and repository identifier. Chosen because `loomy` was already taken on PyPI, combining *lumina* (light) and *moon*. |

## Optimizer (`luminamoon.optimizer`)

| Public Name | Closest Prior Work | Mathematical Scope & Naming Rationale |
| :--- | :--- | :--- |
| **`LuminaV`** | Nadam (Dozat, 2016), AdaBelief (Zhuang et al., 2020), AdamW (Loshchilov & Hutter, 2019) | Combines one-step Convex Lookahead Momentum (`buffer=2`), single-buffer Triangle-Damped CLM (`buffer=1`), `tanh`-free Buffer T (`T1`/`T2`), adaptive coordinate/radial update bounding, Bitwise-BF16 state encoding for FP16, and deterministic 3D Weyl-Kronecker stochastic rounding. Because this combined update rule and low-precision state design differ from standard AdamW, Nadam, or AdaBelief, reusing those names would mislead users. The name pairs *Lumina* (from Lumina Moon, light) with the original `V` suffix chosen when the optimizer was first created (not an acronym), kept unchanged across `1.x` and `2.x` for import stability. |
| **`LuminaV` parameters** (`lr`, `betas`, `eps`, `weight_decay`, `buffer`, `tau`, `lam`, `cautious`, `bound_*`, `stochastic_rounding`, `master_weights`, `fsdp_sync`) | `torch.optim.AdamW` conventions; Cautious Optimizers (Liang et al., 2026); CWD (Chen et al., 2026) | Standard hyperparameters (`lr`, `betas`, `eps`, `weight_decay`) deliberately match `torch.optim.AdamW` for drop-in compatibility. LuminaV-specific arguments use literal names tied directly to their mathematical symbols or behavior (`buffer` for state mode `2`/`1`/`"T2"`/`"T1"`, `tau` for $\tau$, `lam` for $\lambda$, `bound_type`/`bound_ratio`/`bound_floor`, `stochastic_rounding`, `master_weights`, `fsdp_sync`). |
| **`buffer=2` (CLM)** & **`buffer=1` (TD-CLM)** | Nadam (2016), AdaBelief (2020), Boyd & Vandenberghe (2004) | Descriptive names for the two-buffer Convex Lookahead Momentum (`buffer=2`) and single-buffer Triangle-Damped CLM (`buffer=1`, 50% lower state memory) modes. |
| **`Buffer T`** (`buffer="T1"`, `"T2"`) *(replaces `"Triangle Family"` in docs)* | Boyd & Vandenberghe (2004); Lion (Chen et al., 2023, single-buffer contrast) | Aligns documentation directly with the `buffer=2`, `buffer=1`, `buffer="T2"`, and `buffer="T1"` arguments. The `T` refers to the triangle-inequality upper-bound denominator paired with `tanh`-free rational update bounds (`T2` uses 2 state buffers; `T1` uses 1 state buffer and also omits `sqrt`). |
| **`CWD`**, **`RTV`**, **`RPM`** | CWD (Chen et al., ICLR 2026), AdaBelief (2020), classical $\mathrm{SO}(2)$ Cayley transform | `cautious_weight_decay` keeps the established CWD name directly; `variance_type="rtv"` (Rational-Tempered Variance) and `momentum_type="rpm"` (Rotational Pre-Conditioned Momentum, pairwise $\mathrm{SO}(2)$ Cayley rotation) describe their specific mechanisms plainly. |

## Neural Network Components (`luminamoon.nn`)

| Public Name | Closest Prior Work | Mathematical Scope & Naming Rationale |
| :--- | :--- | :--- |
| **`L1BatchNorm2d`** *(replaces deprecated `RaBatchNorm2d`)* | Wu et al. (IEEE TNNLS 2019, Alg. 1 `L1BN`); Hoffer et al. (NeurIPS 2018) | Implements centered Mean Absolute Deviation (MAD) 2D batch normalization from Wu et al. (2019, Alg. 1), including omitting $\sqrt{\pi/2}$ when learnable affine $\gamma$ is enabled. Because the forward and backward math are identical, the primary name is `L1BatchNorm2d`. |
| **`RaNorm`** | Zhang & Sennrich (NeurIPS 2019, `RMSNorm`, Sec. 7); Hoffer et al. (NeurIPS 2018, $L^1$-LayerNorm) | Computes mean-free normalization $x / (\frac{1}{d}\sum \lvert x_i \rvert + \epsilon) \odot \gamma + \beta$ without mean subtraction, without $\sqrt{\pi/2}$, and without `sqrt`. Calling it `L1Norm` would collide with unit-$L_1$ vector normalization ($x / \sum \lvert x_i \rvert$, differing by a factor of $d$), and calling it `L1LayerNorm` would imply mean centering as in Hoffer et al. (2018). Keeping `RaNorm` prevents both collisions while documenting its mean-free $L_1$ formula directly. |
| **`DynamicRaTanh`** | Zhu et al. (CVPR 2025, `DyT`); Chen et al. (CVPR 2026, `Derf`) | Replaces `tanh` / `erf` with the fixed rational `RaTanh(alpha * x + shift; b)` plus a learnable pre-activation shift. The name preserves credit to `DynamicTanh` while marking the `RaTanh` substitution. |
| **Rational `Ra*` primitives** (`RaTanh`, `RaGELU`, `RaSwiGLU`, `RaGLU`, `ra_softmax`, `RaAttention`, `RaMoE`) | Shazeer (2020), Kim et al. (2021), Molina et al. (2020), Boullé et al. (2020), Prieto et al. (2025), Gonçalves et al. (2025), Gale et al. (2023), Dai et al. (2024) | Each name keeps the standard operation name (`Tanh`, `GELU`, `SwiGLU`, `GLU`, `softmax`, `Attention`, `MoE`) and adds the `Ra` prefix only where a fixed, pole-free rational operator or compact-support Cayley-Padé softmax ($\Delta \ge 16$) is substituted. |
| **Standard & architectural modules** (`LinearCrossEntropy`, `QRoPE`, `LatentKVAttention`, `SlotCrossAttention`, `ReversibleDKDBlock`, `OrthogonalHub`, `TwoTierMemory`, `DistanceDecayBias`) | Wijmans et al. (ICLR 2025, CCE), Su et al. (RoFormer), DeepSeek-V2 MLA, RevNet, ALiBi, Slot Attention, FiLM | Plain, descriptive engineering names. `LinearCrossEntropy` uses standard ecosystem naming; `QRoPE` distinguishes $\mathrm{Spin}(4)$ double-quaternion 1D rotation from standard 2D complex RoPE; `LatentKVAttention` describes low-rank KV compression without claiming to be an exact clone of MLA. |
| **`luminamoon.nn`** *(replaces the old `"Ra-Family"` umbrella label)* | N/A | Roughly half of `luminamoon.nn` exports are standard or non-rational layers (`QRoPE`, `LinearCrossEntropy`, `LatentKVAttention`, `ReversibleDKDBlock`, `OrthogonalHub`, `TwoTierMemory`, `L1BatchNorm2d`). Using plain `luminamoon.nn` (*Neural Network Components*) as the package umbrella avoids implying that every layer in the module is purely rational. |

## Data Engine (`luminamoon.data`)

Most core data storage and processing paths in `luminamoon.data` operate on top of the **`Lune`** container family, both on disk (`.lune`) and in memory (`LuneString`, `LuneImage`), while streaming pipeline stages, checkpoints, and device-level byte tensors keep their own descriptive names:

| Public Name | Closest Prior Work | Systems Scope & Naming Rationale |
| :--- | :--- | :--- |
| **`.lune`** (`LuneWriter`, `LuneReader`, `is_lune_file`) | Memory-mapped seekable binary shards | Unified on-disk container storing text, tokens, encoded image blobs, raw RGB image shards (`ImageShard` / `LuneImage`), and multimodal records under one seekable `mmap` format. Feeds `PreTensorPrefetcher`, `DistributedShardPlanner`, and `RemoteRangeReader`. |
| **`LuneString`**, **`LuneImage`** *(replaces deprecated `StringTensor`)* | Neumann & Freitag (2020, Umbra); Pedreira et al. (2022, Velox); Apache Arrow `Utf8View` | In-memory containers used directly by `FastBPETokenizer` (encoding, decoding, and Rust BPE/SuperBPE training), `UnigramTokenizer`, `PackedByteTensor` (`from_lune_string` / `to_lune_string`), `FusedPipeline`, `DataPipeline`, and `LuneReader`. Replaces `StringTensor` so variable-length UTF-8 strings are not framed as numeric tensors; 16-byte `Utf8View`-compatible string views are credited directly to Umbra/Velox/Arrow. |
| **`PackedByteTensor`** | Standard contiguous byte-packed tensors | Keeps its literal name because it represents a device-ready packed byte tensor with Triton kernel access (interoperating with `LuneString`). |
| **`TokenRingBuffer`**, **`FastBPETokenizer`**, **`UnigramTokenizer`**, **`DataPipeline`**, **`SequencePacker`**, **`StateTracker`**, **`StreamDeduplicator`**, **`MinHashDeduplicator`** | Byte-level BPE (Sennrich et al. / GPT-2 / SuperBPE), SentencePiece Unigram (Kudo, 2018), Best-Fit Packing (Ding et al., 2024), MinHash LSH (Broder, 1997; Shrivastava, 2017) | Plain, descriptive engineering names for streaming pipelines, tokenizers, ring buffers, deduplication WALs (`LMWL v2`), crash-safe checkpoints (`LMDL v2`), and Arrow/Parquet export rather than container types. |

## Experimental Modules (`luminamoon.experimental`)

Opt-in research modules under `luminamoon.experimental` (`data`, `nn`, `optimizer`) follow the same naming rules:

- Upstream methods are credited directly in their names where applicable (for example `TMac2BitLinear` for T-MAC 2-bit LUT GEMV, `HadamardRaNorm` / `HadamardKVCacheQuantizer` for Hadamard transforms, and `DynamicRaErf` / `ra_erf` replacing `erf` in `Derf` with the Abramowitz & Stegun 7.1.27 rational approximation).
- Experimental optimizers (`LuminaVL1Experimental`, `LuminaVHybridSpectralExperimental`, `LuminaVExperimentalV21`) carry explicit `Experimental` suffixes and emit `LuminaExperimentalWarning` so they are never mistaken for stable `2.x` APIs.

## Deprecation & Compatibility Window

Whenever a public API name is updated under this policy (such as `StringTensor` -> `LuneString` or `RaBatchNorm2d` -> `L1BatchNorm2d`):

- The previous name remains importable and functional for **at least 3 minor releases** (`2.<minor>.x`), so `isinstance` and `issubclass` checks work both ways where applicable.
- Instantiating the deprecated name emits a `DeprecationWarning` naming the replacement and the scheduled removal version (currently `2.5.0`).
- Warnings can be silenced in scripts or CI by setting `LUMINAMOON_SUPPRESS_WARNINGS=1`.

For full mathematical equations, derivations, and BibTeX citations, see [Theoretical References & Architectural Positioning](../../references/README.md).
