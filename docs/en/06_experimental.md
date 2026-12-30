# Experimental Modules (`luminamoon.experimental`)

`luminamoon.experimental` hosts opt-in research modules for low-bit precision wrappers (FP4 / E8M0 / 2-bit LUT), Hadamard transforms, quaternion projections, rational `erf` normalization, experimental low-bit, spectral, and `v2.2+` candidate optimizers, lossless BF16 compression, and adaptive text filtering. Experimental modules reuse production primitives (one-way `experimental -> production`) without changing stable production APIs.

!!! warning "Stability & Warning Policy"
    Unlike the core `luminamoon` API (`2.x` compatibility policy with at least 3 minor releases of deprecation warnings), `luminamoon.experimental` is **unstable**. Signatures, defaults, and checkpoint formats may change across minor releases. Accessing experimental APIs emits a one-time `LuminaExperimentalWarning` unless `warn=False` is passed.

---

## 1. Capability Detection & Warning Controls

Check hardware support for low-bit execution (native FP8/FP4 Tensor Cores, Triton T2-L1, and Rust experimental FFI) before choosing an experimental precision mode:

```python
from luminamoon.experimental import (
    LuminaExperimentalWarning,
    detect_lowbit_capabilities,
    reset_experimental_warnings,
)

caps = detect_lowbit_capabilities()
print(caps)
```

- `detect_lowbit_capabilities(device=None)` returns a `LowBitCapabilities` dataclass describing the active device's low-bit support.
- `reset_experimental_warnings()` clears the once-per-key warning tracker (useful inside tests).

---

## 2. Experimental Neural Layers (`luminamoon.experimental.nn`)

### 2.1 Scale-Resilient Precision Wrappers (`wrap_scale_resilient` & `PrecisionWrapper`)

Wrap existing `nn.Linear` (and optionally `nn.Conv2d`) layers with block-scaled low-bit / E8M0 quantization, optional Hadamard smoothing, and diagonal scaling without rewriting your model class:

```python
import torch.nn as nn
from luminamoon.experimental.nn import (
    PrecisionWrapper,
    unwrap_scale_resilient,
    wrap_scale_resilient,
)

# Option A: wrap in place
wrap_scale_resilient(
    model,
    mode="auto",          # auto-selects based on device capabilities
    block_size=32,
    use_hadamard=True,
    smooth_diag=True,
    wrap_conv2d=True,
)

# Restore standard nn.Linear / nn.Conv2d modules later
unwrap_scale_resilient(model)

# Option B: container wrapper (wrapped model exposed at wrapped.module)
wrapped = PrecisionWrapper(model, mode="auto", block_size=32)
out = wrapped(x)
original = wrapped.unwrap()
```

### 2.2 2D-Block FP4 Linear (`FP4TranspositionInvariantLinear`)

Block-quantized FP4 linear layer (`quantize_fp4_2d_block`) designed to keep forward and backward transposition blocks aligned:

```python
from luminamoon.experimental.nn import (
    FP4TranspositionInvariantLinear,
    quantize_fp4_2d_block,
)

layer = FP4TranspositionInvariantLinear(in_features=512, out_features=1024, block_size=32)
y = layer(x)
```

### 2.3 Hadamard Normalization & KV-Cache Quantization (`HadamardRaNorm`, `HadamardKVCacheQuantizer`)

Apply block-wise Walsh-Hadamard rotations (`hadamard_transform`) to spread activation outliers before normalization or INT8 KV-cache quantization:

```python
from luminamoon.experimental.nn import (
    HadamardKVCacheQuantizer,
    HadamardRaNorm,
    hadamard_transform,
)

norm = HadamardRaNorm(normalized_shape=512, block_size=16, inverse_transform=True)
y = norm(x)

kv_quant = HadamardKVCacheQuantizer(block_size=16)
q_int8, scales = kv_quant.quantize(k_cache)
k_restored = kv_quant.dequantize(q_int8, scales, invert=True, dtype=k_cache.dtype)
```

### 2.4 2-Bit LUT Linear (`TMac2BitLinear`) & Quaternion Linear (`QuaternionLinear`)

- **`TMac2BitLinear`**: Packs symmetric 4-level 2-bit (`{-1.5, -0.5, +0.5, +1.5}`) quantized weights (`pack_2bit_weights` / `unpack_2bit_weights`) and evaluates matrix-vector products via lookup tables (`tmac_2bit_gemv_lut`). Convert an existing layer with `TMac2BitLinear.from_float(linear)`.
- **`QuaternionLinear` / `quaternion_linear`**: Hamilton-product linear projection over 4-component quaternion channels (`in_features` and `out_features` divisible by 4).

```python
import torch.nn as nn
from luminamoon.experimental.nn import QuaternionLinear, TMac2BitLinear

lin_2bit = TMac2BitLinear.from_float(nn.Linear(512, 512))
y_2bit = lin_2bit(x)

q_lin = QuaternionLinear(in_features=512, out_features=512)
y_quat = q_lin(x)
```

### 2.5 Rational Dynamic `erf` Normalization (`DynamicRaErf`, `ra_erf`)

Normalization-free point-wise layer (`Derf`-style) backed by the Abramowitz & Stegun 7.1.27 rational approximation of $\mathrm{erf}(x)$ (zero `exp`, zero `erf`, zero `sqrt`, max absolute error $\le 5 \times 10^{-4}$, $C^1$ smooth at $x = 0$). Reuses shape validation and dtype casting helpers from production `DynamicRaTanh` and supports both PyTorch and NumPy inputs:

```python
from luminamoon.experimental.nn import DynamicRaErf, ra_erf

y = ra_erf(x)
norm = DynamicRaErf(normalized_shape=512, alpha_init=0.5, shift_init=0.0)
out = norm(x)
```

---

## 3. Experimental Optimizers & Schedulers (`luminamoon.experimental.optimizer`)

### 3.1 Packed Low-Bit Optimizer (`LuminaVL1Experimental`)

Experimental optimizer with packed FP8/FP4 state, configurable `state_mode` (`"auto"` or explicit packed low-bit mode), RTV variance tempering, and optional periodic variance resets (`v_reset_interval`):

```python
from luminamoon.experimental.optimizer import LuminaVL1Experimental, native_fp8_supported

print("Native FP8 supported:", native_fp8_supported("cuda"))

opt = LuminaVL1Experimental(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.1,
    state_mode="auto",
    variance_type="rtv",
    block_size=32,
    cautious=True,
    cautious_weight_decay=True,
)
print("Optimizer state bytes:", opt.state_bytes())
```

### 3.2 Tiled Hybrid Spectral Optimizer (`LuminaVHybridSpectralExperimental`) & L1 Sphere Projection

Applies tiled Newton-Schulz orthogonalization (`tiled_newton_schulz`) to 2D weight updates with optional L1-sphere projection (`L1SphereConstraint` / `project_l1_sphere`). By default (`non_2d_backend="luminav"`), supported non-2D parameters (1D biases, normalization scales, and higher-rank tensors) are delegated to a managed production `LuminaV(buffer="t2")` instance exposed via `opt.aux_optimizer`; set `non_2d_backend="eager"` to keep non-2D updates on the pure-Python T2-L1 path:

```python
from luminamoon.experimental.optimizer import (
    L1SphereConstraint,
    LuminaVHybridSpectralExperimental,
)

opt = LuminaVHybridSpectralExperimental(
    model.parameters(),
    lr=1e-3,
    weight_decay=0.01,
    tile_size=64,
    ns_steps=5,
    cautious=True,
    l1_sphere_radius=None,
    non_2d_backend="luminav",
)
```

### 3.3 Scaled Weight Decay Scheduler (`ScaledWeightDecayScheduler`)

Rescales per-group weight decay relative to the active learning rate and `lr_max` after each scheduler step:

```python
from luminamoon.experimental.optimizer import ScaledWeightDecayScheduler

swd = ScaledWeightDecayScheduler(opt, lr_max=3e-4)

# Inside training loop, right after lr_scheduler.step():
lr_scheduler.step()
swd.step()
```

### 3.4 Candidate Optimizer Prototype (`LuminaVExperimentalV21`)

Tests candidate optimizer features for future `v2.2+` evaluation (without committing to promotion in a specific release) on top of production Weyl stochastic rounding (`torch_ops._sr_quantize`) and rational step bounding (`torch_ops._rational_bound_torch`):

- `cautious: bool | Literal["off", "full", "momentum"] = False`: adds `"momentum"` masking (discrete-time adaptation of continuous-time Liang et al., ICLR 2026 Eq. 5) alongside `"full"` (`True`) and `"off"` (`False`).
- `beta2_state: Optional[float] = None`: decouples the momentum state decay horizon from `betas[0]` in `buffer="1"` (0 extra bytes). With `cautious=False, beta2_state=None, eco_feedback=False`, `buffer="1"` matches the production `LuminaV(buffer="t1")` $\beta_1^2$ lookahead, triangle-inequality upper-bound denominator, and rational step bound; `buffer="t2"` uses a zero-sqrt L1 gradient-momentum residual prototype.
- `eco_feedback: bool = False` (`eco_alpha=0.25`): bounded zero-memory BF16/FP16 weight quantization error-feedback adaptation (inspired by ECO, Nikdan et al., ICML 2026).
- `fp16_b_safe_ratio` / `fp16_b_safe_floor`: configurable pure-FP16 step-safety calibration.

```python
from luminamoon.experimental.optimizer import LuminaVExperimentalV21

opt = LuminaVExperimentalV21(
    model.parameters(),
    lr=3e-4,
    buffer="1",
    cautious="momentum",
    beta2_state=0.95,
    eco_feedback=False,
)
```

### 3.5 FP16 Fused Grad-Scale Optimizer & Mixed-Precision Modes (`LuminaVFP16FusedExperimental`, `FusedFP16GradScaler`)

Designed for two low-precision training setups without modifying stable `LuminaV`:

1. **Pure `FP16` on pre-Ampere GPUs (`sm_70` / `sm_75`, such as Tesla T4)**: Standard `torch.amp.GradScaler.unscale_()` does not accept `float16` gradients, and in-place `p.grad.div_(scale)` rounds small gradients into FP16 subnormals or zero. `LuminaVFP16FusedExperimental` divides by `grad_scale` inside FP32 registers inside the fused Triton kernel before updating Bitwise-BF16 moment states (`6.00 bytes/param`), paired with `FusedFP16GradScaler` for finiteness checks and dynamic scale backoff/growth.
2. **`FP16` weights + `torch.amp.autocast("cuda", dtype=torch.bfloat16)` on `sm_80+` GPUs (no `GradScaler` needed)**: Keeping parameters in `float16` provides 10 mantissa bits (versus 7 in `bfloat16`), while running forward and backward under `autocast(BF16)` provides 8 exponent bits so activations and gradients avoid typical FP16 overflow/underflow without a dynamic grad scaler, and Bitwise-BF16 state promotion keeps optimizer state compact. Note that this `sm_80+` mixed-precision pattern is experimental and its FP16-to-BF16 matmul casting overhead has not yet been benchmarked on GPU.

```python
import torch
from luminamoon.experimental.optimizer import (
    FusedFP16GradScaler,
    LuminaVFP16FusedExperimental,
)

# Mode A: Pure FP16 on sm_75 (Tesla T4) with fused FP32-register unscaling
opt = LuminaVFP16FusedExperimental(model.parameters(), lr=3e-4, weight_decay=0.01)
scaler = FusedFP16GradScaler(init_scale=4096.0)

opt.zero_grad(set_to_none=True)
loss = compute_loss(model(x), y)
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()

# Mode B: FP16 weights + autocast(BF16) on sm_80+ (no GradScaler needed)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    loss = compute_loss(model(x), y)
loss.backward()
opt.step(grad_scale=1.0)
```

---

## 4. Experimental Data Utilities (`luminamoon.experimental.data`)

- **`F2LinearHashPartitioner(num_shards, *, seed=None)`**: Deterministic $\mathbb{F}_2$-linear shard assignment (`partition_one(key)` / `partition_batch(keys)`).
- **`compress_bf16_lossless` / `decompress_bf16_lossless`**: Byte-plane lossless compression for BF16 tensors (`codec="zlib"` or `"rle"`) for smaller checkpoint transfers.
- **`AdaptiveQualityFilter(predicates=None, *, quality_filter=None, reorder_every=256)`**: Cost-and-selectivity adaptive conjunction reordering (Velox Sec. 4.3.1 / 4.5.1) wrapping production `luminamoon.data.quality.QualityFilter` with drop-in `is_high_quality`, `filter_flags`, `filter_batch`, `__call__`, and `filter_stats()` methods:

```python
import torch
from luminamoon.data.quality import QualityFilter
from luminamoon.experimental.data import (
    AdaptiveQualityFilter,
    F2LinearHashPartitioner,
    compress_bf16_lossless,
    decompress_bf16_lossless,
)

partitioner = F2LinearHashPartitioner(num_shards=8, seed=42)
shard_ids = partitioner.partition_batch([101, 202, 303])

w = torch.randn(256, 256, dtype=torch.bfloat16)
blob = compress_bf16_lossless(w, level=3, codec="zlib")
w_restored = decompress_bf16_lossless(blob)
assert torch.equal(w, w_restored)

af = AdaptiveQualityFilter(
    predicates=[("no_spam", lambda s: not s.startswith("SPAM:"))],
    quality_filter=QualityFilter(min_chars=16),
    reorder_every=128,
)
kept = af(["SPAM: junk", "Clean technical documentation paragraph."])
```
