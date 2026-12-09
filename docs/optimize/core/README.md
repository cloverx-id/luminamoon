# `luminav-core`: Mathematical Foundations & State Invariants

`luminav-core` is the foundational dependency of the LuminaV optimizer workspace. It contains pure mathematical specifications, fixed-size parameter state buffers, precision conversions, and deterministic, unbiased bitwise stochastic rounding routines (zero-mean rounding error in expectation over the random seed) without platform-specific SIMD or GPU code.

---

## 1. Mathematical Formulations

For step $t = \max(\mathrm{step}, 1)$, parameter vector $p _ {\text{init}} \in \mathbb{R}^N$, and raw gradient $g _ {\text{raw}} \in \mathbb{R}^N$, `luminav-core` sanitizes inputs and residuals before computing updates (`sanitize_gradient`, `clamp_residual`):

```math
g_t = \begin{cases} \mathrm{clamp}(g _ {\text{raw}}, -10^{18}, 10^{18}) & \text{if } \mathrm{isfinite}(g _ {\text{raw}}) \text{ and } \lvert g _ {\text{raw}} \rvert < 10^{38} \\ 0 & \text{otherwise} \end{cases}
```

### 1.1 Dual-Buffer Convex Lookahead Momentum (`buffer=2` / CLM)

Dual-buffer mode tracks first-order momentum $m_t$, one-step convex lookahead numerator $\tilde{m}_t$, and second-moment gradient-momentum residual variance $v_t$ over the clamped residual $d_t^{(\text{B2})} = \mathrm{clamp}(g_t - m_t, -10^{18}, 10^{18})$:

$$
m_t = \beta_1 m _ {t-1} + (1 - \beta_1) g_t, \qquad \tilde{m}_t = \beta_1 m_t + (1 - \beta_1) g_t = \beta_1^2 m _ {t-1} + (1 - \beta_1^2) g_t
$$

$$
d_t^{(\text{B2})} = \mathrm{clamp}(g_t - m_t, -10^{18}, 10^{18}), \qquad v_t = \beta_2 v _ {t-1} + (1 - \beta_2) \left(d_t^{(\text{B2})}\right)^2
$$

> **Note**: Under FP16 parameter/state containers, optimizer states are encoded as Bitwise-BF16 inside the 16-bit container, retaining an 8-bit exponent range without capping $v_t$ at `65000.0`. When `variance_type="rtv"` is enabled on 2-buffer modes for $t > 1$, large residual magnitudes $\lvert d_t\rvert$ are rationally tempered relative to `variance_temper` $\cdot \max(\sigma _ {\text{prev}}, \lvert m _ {\text{prev}}\rvert)$ before updating $v_t$.

Bias-corrected scaling and degree-(13, 6) minimax rational hyperbolic tangent projection (`tanh_minimax_f32`):

$$
\hat{\beta} _ {1, t} = 1 - \beta_1^{t+1}, \qquad \hat{\beta} _ {2, t} = \max(1 - \beta_2^t, 10^{-15})
$$

$$
\sigma_t = \left(\frac{\hat{\beta} _ {1, t} \cdot \tau}{\sqrt{\hat{\beta} _ {2, t}}}\right) \sqrt{\max(v_t, 0)} + \epsilon _ {\text{eff}} \cdot \hat{\beta} _ {1, t} \cdot \tau, \qquad u_t^{(\text{B2})} = \tanh _ {\mathrm{rat}[13/6]}\left(\frac{\tilde{m}_t}{\max(\sigma_t, 10^{-12})}\right)
$$

In `tanh_minimax_f32` (adapted from LLVM/MLIR `TanhApproximation` with coefficients originating from Eigen `generic_fast_tanh_float`; see `NOTICE`), $x$ is clamped to $[-7.9988117, 7.9988117]$ and evaluated via Horner's method as $\frac{x P(x^2)}{Q(x^2)} = \frac{x \sum _ {k=0}^6 a_k x^{2k}}{\sum _ {k=0}^3 b_k x^{2k}}$ using the following single-precision constants:

| Numerator Coefficient | Value (`f32`) | Denominator Coefficient | Value (`f32`) |
| :--- | :--- | :--- | :--- |
| $a_0$ (`ALPHA_1`) | `4.8935246e-3` | $b_0$ (`BETA_0`) | `4.8935246e-3` |
| $a_1$ (`ALPHA_3`) | `6.3726193e-4` | $b_1$ (`BETA_2`) | `2.2684346e-3` |
| $a_2$ (`ALPHA_5`) | `1.4857224e-5` | $b_2$ (`BETA_4`) | `1.1853471e-4` |
| $a_3$ (`ALPHA_7`) | `5.122297e-8` | $b_3$ (`BETA_6`) | `1.1982584e-6` |
| $a_4$ (`ALPHA_9`) | `-8.604672e-11` | | |
| $a_5$ (`ALPHA_11`) | `2.000188e-13` | | |
| $a_6$ (`ALPHA_13`) | `-2.7607684e-16` | | |

### 1.2 Single-Buffer Triangle-Damped Convex Lookahead Momentum (`buffer=1` / TD-CLM)

Single-buffer mode (`TD-CLM`, formerly termed Triangle-Defect CLM in `v2.0.0`) drops the second-order variance buffer $v_t$ (cutting optimizer state memory by 50%) and bounds the convex lookahead numerator $\tilde{m}_t = w_1 m _ {t-1} + w_2 g_t$ ($w_1, w_2 \ge 0$, $w_1 + w_2 = 1$) via the **triangle-inequality upper bound on convex combinations** $\lvert w_1 m _ {t-1} + w_2 g_t \rvert \le w_1 \lvert m _ {t-1} \rvert + w_2 \lvert g_t \rvert$ (Boyd & Vandenberghe, 2004, Sec. 3.1.5 & App. A.1.2–A.1.3) plus the **$L_1$ residual damping penalty** $\delta_t = \lambda \lvert d_t^{(\text{B1})} \rvert$ over the gradient-momentum residual $d_t^{(\text{B1})} = \mathrm{clamp}(g_t - m _ {t-1}, -10^{18}, 10^{18})$:

$$
w_1 = \beta_1^2, \qquad w_2 = 1 - \beta_1^2, \qquad \tilde{m}_t = w_1 m _ {t-1} + w_2 g_t
$$

$$
d_t^{(\text{B1})} = \mathrm{clamp}(g_t - m _ {t-1}, -10^{18}, 10^{18}), \qquad \delta_t = \lambda \left\lvert d_t^{(\text{B1})} \right\rvert
$$

$$
\mathcal{E}_t = w_1 \lvert m _ {t-1} \rvert + w_2 \lvert g_t \rvert + \delta_t + \epsilon _ {\text{eff}}, \qquad u_t^{(\text{B1})} = \frac{\tilde{m}_t}{\mathcal{E}_t} \in (-1, 1), \qquad m_t = \beta_1 m _ {t-1} + (1 - \beta_1) g_t
$$

**Symmetric Penalty Calibration (Proposition 1)**: When $\beta_1 \in (\sqrt{3}/2, 1)$ (so $w_2 < 1/4$ and $w_1 > w_2$), choosing $\lambda^*$ balances two transient regimes relative to $\lambda = 0$ (ignoring $\epsilon _ {\text{eff}}$):
- *Isolated spike* ($m _ {t-1} = 0$, $g_t \ne 0$): $\lvert d_t \rvert = \lvert g_t \rvert$, so $u _ {\text{spike}} = \frac{w_2}{w_2 + \lambda} \mathrm{sgn}(g_t)$, yielding magnitude $\lvert u _ {\text{spike}} \rvert = \frac{w_2}{w_2 + \lambda}$.
- *Sign reversal* ($g_t = -m _ {t-1}$, $m _ {t-1} \ne 0$): $\lvert d_t \rvert = 2\lvert m _ {t-1} \rvert$, so $u _ {\text{rev}} = \frac{w_1 - w_2}{1 + 2\lambda} \mathrm{sgn}(m _ {t-1})$, yielding magnitude $\lvert u _ {\text{rev}} \rvert = \frac{w_1 - w_2}{1 + 2\lambda}$.

Equating the two magnitudes $\lvert u _ {\text{spike}} \rvert = \lvert u _ {\text{rev}} \rvert$, i.e., $\frac{w_2}{w_2 + \lambda} = \frac{w_1 - w_2}{1 + 2\lambda}$ (with $w_1 = 1 - w_2$), gives $\lambda^* = \frac{2 w_2^2}{1 - 4 w_2} = \frac{2(1 - \beta_1^2)^2}{4\beta_1^2 - 3}$, which evaluates to $\lambda^* \approx 0.3008$ at $\beta_1 = 0.9$ (hence default `lam=0.3`).

### 1.3 Triangle Family (T-Family, `buffer="T2"` & `buffer="T1"`)

The **Triangle Family (T-Family)** modes use the same triangle-inequality upper bound $\lvert \tilde{m}_t \rvert = \lvert w_1 m _ {t-1} + w_2 g_t \rvert \le w_1 \lvert m _ {t-1} \rvert + w_2 \lvert g_t \rvert < \mathcal{E}_t$ (so adding non-negative damping terms preserves $u_t \in (-1, 1)$ algebraically) together with `tanh`-free rational update bounds:

- **Two-Buffer Triangle Family (`buffer="T2"`)**: Uses the lagged residual $d_t = \mathrm{clamp}(g_t - m _ {t-1}, -10^{18}, 10^{18})$ (unlike `buffer=2`, which uses $m_t$) to update $v_t = \beta_2 v _ {t-1} + (1 - \beta_2) d_t^2$ (stored with Bitwise-BF16 encoding inside 16-bit FP16 state containers so $v_t$ retains an 8-bit exponent range), with bias-corrected scale $\sigma_t^{(\text{T2})} = \sqrt{\frac{\max(v_t, 0)}{\hat{\beta} _ {2, t}}}$:

$$
d_t = \mathrm{clamp}(g_t - m _ {t-1}, -10^{18}, 10^{18}), \qquad \mathcal{E}_t^{(\text{T2})} = w_1 \lvert m _ {t-1} \rvert + w_2 \lvert g_t \rvert + 0.5\lambda \lvert d_t \rvert + 0.5\lambda \sigma_t^{(\text{T2})} + \epsilon _ {\text{eff}}, \qquad u_t^{(\text{T2})} = \frac{\tilde{m}_t}{\mathcal{E}_t^{(\text{T2})}} \in (-1, 1)
$$

- **Single-Buffer Triangle Family (`buffer="T1"`)**: Omits the variance buffer $v_t$ (50% state memory reduction) and uses the same update quotient as TD-CLM ($u_t^{(\text{T1})} = u_t^{(\text{B1})}$), paired with rational coordinate and radial bounds:

$$
\mathcal{E}_t^{(\text{T1})} = w_1 \lvert m _ {t-1} \rvert + w_2 \lvert g_t \rvert + \lambda \lvert d_t \rvert + \epsilon _ {\text{eff}}, \qquad u_t^{(\text{T1})} = \frac{\tilde{m}_t}{\mathcal{E}_t^{(\text{T1})}} \in (-1, 1)
$$

Both T-Family modes replace $\tanh$ in coordinate and radial update bounds with rational bounds (`apply_coordinate_bound_t2`, `compute_radial_bound_scale_t2`), where $s_i = s _ {t, i}$ is the scaled update coordinate before bounding, $f = \mathrm{bound} _ {\text{floor}}$ (default $10^{-2}$), and $r = r_t$ is the normalized radial ratio:

$$
b_i = \rho \cdot (\lvert p _ {\text{init}, i} \rvert + f), \qquad s _ {\text{bounded}, i} = \frac{b_i (b_i + \lvert s_i \rvert) s_i}{b_i (b_i + \lvert s_i \rvert) + s_i^2}, \qquad \mathrm{scale} _ {\text{radial}} = \frac{1 + r}{1 + r + r^2}
$$

### 1.4 Pairwise Cayley Rotational Pre-Conditioned Momentum (`momentum_type="rpm"`, Opt-In)

When `momentum_type="rpm"` is enabled (supported across all four buffer modes with zero extra state buffers), adjacent pairs $(m _ {2k}, m _ {2k+1})$ of the previous momentum $m _ {t-1}$ are rotated toward the corresponding sanitized gradient pair $(g _ {2k}, g _ {2k+1})$ via an exact $\mathrm{SO}(2)$ Cayley transform (`apply_rpm_pair` in `src/math.rs`) before computing the lookahead and EMA updates (an unpaired trailing odd coordinate is left unchanged):

$$
s_m = \max(|m_0|, |m_1|), \quad s_g = \max(|g_0|, |g_1|), \quad \tilde{m} = \frac{m}{s_m}, \quad \tilde{g} = \frac{g}{s_g}
$$

$$
c = \tilde{m}_0 \tilde{g}_1 - \tilde{m}_1 \tilde{g}_0, \qquad d = \tilde{m}_0 \tilde{g}_0 + \tilde{m}_1 \tilde{g}_1, \qquad s = \frac{(1 - \beta_1)\,c}{2|d| + |c| + \epsilon / (s_m s_g)}
$$

$$
c _ {\text{rot}} = \frac{1 - s^2}{1 + s^2}, \qquad s _ {\text{rot}} = \frac{2s}{1 + s^2}, \qquad (m_0', m_1') = (m_0 c _ {\text{rot}} - m_1 s _ {\text{rot}},\; m_0 s _ {\text{rot}} + m_1 c _ {\text{rot}})
$$

Pair infinity-norm rescaling prevents intermediate overflow, and $c _ {\text{rot}}^2 + s _ {\text{rot}}^2 = 1$ preserves pair $L_2$ norm without trigonometric or square-root instructions (pairs with $s_m = 0$, $s_g = 0$, or non-finite $\epsilon / (s_m s_g)$ pass through unchanged).

### 1.5 Cautious Masking, Update Bounds, 1-Pass EMA & Final Update

- **Cautious Update Condition**: When `cautious=True`, updates apply only along aligned coordinates ($u _ {\text{eff}, t} = u_t \odot \mathcal{M}_t$); otherwise $u _ {\text{eff}, t} = u_t$ and $\gamma_t = 1.0$:

$$
\mathcal{M}_t = \mathbb{I}(u_t \odot g_t > 0), \qquad \bar{m}_t = \mathrm{clip}\left(\frac{\sum _ i \mathcal{M} _ {t,i}}{\max(N, 1)}, c _ {\text{min}}, 1.0\right), \qquad \gamma _ {\text{target}, t} = \frac{1}{\bar{m}_t}
$$

With `cautious=True`, the applied alignment scalar is $\gamma_t = \gamma _ {\text{target}, t}$ in 2-Pass mode or at $t = 1$, and $\gamma_t = \mathrm{sc}[3] _ {t-1}$ in 1-Pass mode for $t > 1$.

- **Coordinate-Wise Bound (`bound_type="coordinate"`)** for `buffer=1` and `buffer=2` (with $\rho = \mathrm{bound} _ {\text{ratio}}$, $f = \mathrm{bound} _ {\text{floor}}$ defaulting to $10^{-2}$, and $s_t = \eta \cdot u _ {\text{eff}, t} \cdot \gamma_t$; T-Family uses the rational bound in Section 1.3):

$$
b_i = \rho \cdot \sqrt{p _ {\text{init}, i}^2 + f^2}, \qquad s _ {\text{bounded}, i} = b_i \cdot \tanh _ {\mathrm{rat}[13/6]}\left(\frac{s _ {t, i}}{b_i}\right)
$$

- **Radial ($L_2$-Norm) Bound (`bound_type="radial"`)** (T-Family guards $R$ with $\max(R, 10^{-12})$ and computes $\beta _ {\text{target}, t} = \frac{1 + r_t}{1 + r_t + r_t^2}$):

```math
R = \rho \cdot \max(\lVert p _ {\text{init}} \rVert_2, 1.0), \qquad r_t = \frac{\eta \cdot \gamma _ {\text{eff}} \lVert u _ {\text{eff}, t} \rVert_2}{R}, \qquad \beta _ {\text{target}, t} = \begin{cases} 1.0 & \text{if } r_t < 10^{-4} \\ \dfrac{\tanh _ {\mathrm{rat}[13/6]}(r_t)}{\max(r_t, 10^{-8})} & \text{otherwise} \end{cases}
```

Here $\gamma _ {\text{eff}} = 1.0$ when `cautious=False`, $\gamma _ {\text{target}, t}$ in 2-Pass mode (or $t = 1$), and the updated $\mathrm{sc}[3]_t$ when computing the post-step radial target in 1-Pass mode ($t > 1$). The applied radial factor scales the step as $s _ {\text{bounded}} = s_t \cdot \beta_t$, where $\beta_t = \beta _ {\text{target}, t}$ in 2-Pass mode (or $t = 1$) and $\beta_t = \mathrm{sc}[4] _ {t-1}$ in 1-Pass mode for $t > 1$.

- **1-Pass EMA Schedule (`fused_single_pass=True`)**: With `v2.1.0` defaults (`cautious=False` and `bound_type="coordinate"`), no global scalar reductions are needed, so the kernel runs an elementwise single-pass update directly from step $t = 1$ with zero EMA lag. When `cautious=True` or `bound_type="radial"` is enabled, step $t = 1$ runs a two-pass reduction so $\gamma_1 = \gamma _ {\text{target}, 1}$ and $\beta_1 = \beta _ {\text{target}, 1}$; for $t > 1$, the kernel applies lagged scalars $\mathrm{sc}[3] _ {t-1}$ and $\mathrm{sc}[4] _ {t-1}$ in one pass, then updates the EMA accumulators ($\alpha = 0.95$ for `buffer=1`/`"T1"`, $\alpha = 0.80$ for `buffer=2`/`"T2"`). For the radial bound scale $\mathrm{sc}[4]_t$, tightening steps ($\beta _ {\text{target}, t} < \mathrm{sc}[4] _ {t-1}$) use fast asymmetric decay $\alpha _ {\text{eff}} = \min(\alpha, 0.10)$ while relaxation steps use $\alpha _ {\text{eff}} = \alpha$:

$$
\mathrm{sc}[3]_t = \alpha\,\mathrm{sc}[3] _ {t-1} + (1 - \alpha)\,\gamma _ {\text{target}, t}, \qquad \mathrm{sc}[4]_t = \alpha _ {\text{eff}}\,\mathrm{sc}[4] _ {t-1} + (1 - \alpha _ {\text{eff}})\,\beta _ {\text{target}, t}
$$

- **FP16 Safety Bound & Decoupled / Cautious Weight Decay**: When the parameter dtype is `Float16`, safety radius $b _ {\text{safe}, i} = \max(0.01 \lvert p _ {\text{init}, i} \rvert, 1.5 \times 10^{-4})$ is enforced. Under `BoundType::Coordinate`, it is folded into a single bounding pass via $b _ {\text{eff}, i} = \min(b _ {\text{coord}, i}, b _ {\text{safe}, i})$; under `BoundType::Radial` and `BoundType::None`, it is applied directly to the scaled step using the active mode's bound (`apply_rational_bound` for T-Family or degree-(13, 6) minimax rational $\tanh$ otherwise). Decoupled weight decay then applies $p_t = p _ {\text{init}} (1 - \eta\,\mathrm{wd}) - s _ {\text{bounded}}$ (or only on coordinates where $s _ {\text{bounded}, i} \cdot p _ {\text{init}, i} \ge 0$ when `cautious_weight_decay=True`).

---

## 2. Deterministic Bitwise Stochastic Rounding

When operating in BF16 or FP16 without FP32 master weights, standard Round-to-Nearest-Even (RNE) causes gradient stagnation under small updates $\lvert \Delta w \rvert < 2^{-8} \lvert w \rvert$ (`BF16`) or $\lvert \Delta w \rvert < 2^{-11} \lvert w \rvert$ (`FP16`). `luminav-core` implements deterministic, unbiased bitwise stochastic rounding (zero-mean rounding error in expectation over the random seed):

$$
x _ {\text{sr}} = \mathcal{Q}\left(x + \mathrm{Uniform}[0, 1) \cdot \Delta _ {\text{ULP}}\right)
$$

Generated using a 32-bit MurmurHash3-style spatial bit-avalanche finalizer (`fmix32` variant with `0x85EB_5A6B`, `_prng`) combined with 3D Weyl-Kronecker quasirandom step offsets (`_prng_weyl`) in `src/prng.rs`:

- **Spatial Seed & 3D Weyl Offset Derivation (`src/prng.rs`)**:
  - `seed_m = (seed + param_index * 10007) & 0x7FFFFFFF` (`derive_spatial_seeds`)
  - `seed_p = (seed_m + 0x55555555) & 0x7FFFFFFF`
  - `seed_v = (seed_m + 0x2A6D365B) & 0x7FFFFFFF` (`derive_variance_seed`)
  - `weyl_m = (step.max(1) as u32).wrapping_mul(0x6A09_E667)` (`WEYL_C_SQRT2`)
  - `weyl_v = (step.max(1) as u32).wrapping_mul(0xBB67_AE85)` (`WEYL_C_SQRT3`)
  - `weyl_p = (step.max(1) as u32).wrapping_mul(0x9E37_79B9)` (`WEYL_C_PHI`)
- **Unsigned 32-Bit Logical-Shift Finalizer (`_prng_weyl(base_seed, idx, step_offset)`)**:
  - `z = (idx as u32).wrapping_add(seed as u32).wrapping_sub(1640531527)`
  - `z = (z ^ (z >> 16)).wrapping_mul(0x85EB_5A6B)`
  - `z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35)`
  - `h = (z ^ (z >> 16)).wrapping_add(step_offset)`
  - All shifts are unsigned 32-bit logical right shifts (native `u32` in Rust/SIMD/CubeCL/NumPy, and bit-masked logical shifts on `int32` in PyTorch Eager and Triton GPU so all 6 backends produce identical 32-bit values).
- **Target Precision Bitwise Quantization**:
  - **BF16 (`stochastic_round_bf16_bits_weyl`)**: Extracts the top 16 random bits `noise = _prng_weyl(base_seed, idx, step_offset) >> 16`, adds them to the FP32 magnitude bits, clears the truncated 16 bits, clamps magnitudes above `0x7F7F0000`, and restores the sign bit (passing NaNs through as quiet NaNs `0x0040_0000` with lower 16 bits cleared).
  - **FP16 (`stochastic_round_fp16_bits_weyl`)**: Adapts the subnormal shift width from the FP32 biased exponent `exp_f32`: `total_shift = 13 + clip(113 - exp_f32, 0, 11)`. Values with `exp_f32 < 103` ($\lvert x \rvert < 2^{-24}$) apply unbiased stochastic rounding across $(0, 2^{-24})$, rounding magnitude up to $2^{-24}$ (`0x3380_0000`) with probability $\lvert x \rvert / 2^{-24}$ and to $0$ otherwise; remaining values add the top `total_shift` bits `noise = _prng_weyl(base_seed, idx, step_offset) >> (32 - total_shift)`, truncate low bits, clamp at `0x477FE000` ($65504.0$), restore sign, and encode via `f32_to_f16_bits_rne`.
  - **Bitwise-BF16 State Promotion**: Whenever state containers are `float16` (`state_dtype_mode == Float16`, which covers both `master_weights="none"` and `master_weights="semi"` on `float16` parameters), state quantization maps `state_dtype_mode` to `BFloat16`, storing BF16 bit patterns inside the existing 16-bit state containers to keep an 8-bit exponent dynamic range without extra state memory.

---

## 3. Data Structures (`src/state.rs` & `src/config/`)

```rust
pub struct ParamState {
    pub step: u64,
    pub buf_count: BufferMode,
    pub scratch: ScratchBuffer,       // 6-element [mask_sum, u_sq_sum, p_sq_sum, cautious_scale, bound_scale, _reserved]
    pub exp_avg: Vec<f32>,
    pub exp_avg_sq: Option<Vec<f32>>, // None when buf_count is TdClm or T1
    pub master_param: Option<Vec<f32>>,
}
```

- When `buffer == BufferMode::TdClm` or `BufferMode::T1`, `exp_avg_sq` is never allocated, reducing memory allocation pressure to a single vector per parameter (50% state memory reduction).

---

## 4. References

- S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004 (Sec. 2.1.4 p. 24, Sec. 3.1.5 p. 73, App. A.1.2–A.1.3 pp. 634–635).
- T. Dozat, "Incorporating Nesterov momentum into Adam," *ICLR Workshop*, pp. 1–4, 2016.
- M. R. Zhang, J. Lucas, J. Ba, and G. E. Hinton, "Lookahead optimizer: $k$ steps forward, 1 step back," *NeurIPS*, vol. 32, pp. 9593–9604, 2019.
- J. Zhuang *et al.*, "AdaBelief optimizer: Adapting stepsizes by the belief in observed gradients," *NeurIPS*, vol. 33, pp. 18795–18806, 2020.
- S. Taniguchi *et al.*, "ADOPT: Modified Adam can converge with any $\beta_2$ with the optimal rate," *NeurIPS*, vol. 37, pp. 72438–72474, 2024.
- W. Jiang *et al.*, "Adaptive variance reduction for stochastic optimization under weaker assumptions," *NeurIPS*, vol. 37, pp. 22047–22080, 2024.
- K. Liang, L. Chen, B. Liu, and Q. Liu, "Cautious optimizers: Improving training with one line of code," *ICLR*, pp. 106538–106563, 2026.
- L. Chen *et al.*, "Cautious weight decay," *ICLR*, pp. 126743–126774, 2026.
- A. Brock, S. De, S. L. Smith, and K. Simonyan, "High-performance large-scale image recognition without normalization," *ICML*, vol. 139, pp. 1059–1071, 2021.
- S. Gupta, A. Agrawal, K. Gopalakrishnan, and P. Narayanan, "Deep learning with limited numerical precision," *ICML*, vol. 37, pp. 1737–1746, 2015.
- T. Yu *et al.*, "COLLAGE: Light-weight low-precision strategy for LLM training," *ICML*, vol. 235, pp. 57459–57479, 2024.
- K. Ozkara, T. Yu, and Y. Park, "Stochastic rounding for LLM training: Theory and practice," *AISTATS*, vol. 258, pp. 4402–4410, 2025.
