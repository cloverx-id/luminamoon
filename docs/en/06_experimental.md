# Experimental Modules (`luminamoon.experimental`)

`luminamoon.experimental` hosts opt-in, PyTorch-backed research modules for low-bit precision wrappers (FP4 / E8M0 / 2-bit LUT), Hadamard transforms, quaternion projections, experimental low-bit and spectral optimizers, and lossless BF16 compression.

!!! warning "Stability & Warning Policy"
    Unlike the core `luminamoon` API (`2.x` compatibility policy with 5–8 minor-release deprecation windows), `luminamoon.experimental` is **unstable**. Signatures, defaults, and checkpoint formats may change across minor releases. Accessing experimental APIs emits a one-time `LuminaExperimentalWarning` unless `warn=False` is passed.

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

Applies tiled Newton-Schulz orthogonalization (`tiled_newton_schulz`) to 2D weight updates with optional L1-sphere projection (`L1SphereConstraint` / `project_l1_sphere`):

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

---

## 4. Experimental Data Utilities (`luminamoon.experimental.data`)

- **`F2LinearHashPartitioner(num_shards, *, seed=None)`**: Deterministic $\mathbb{F}_2$-linear shard assignment (`partition_one(key)` / `partition_batch(keys)`).
- **`compress_bf16_lossless` / `decompress_bf16_lossless`**: Byte-plane lossless compression for BF16 tensors (`codec="zlib"` or `"rle"`) for smaller checkpoint transfers:

```python
import torch
from luminamoon.experimental.data import (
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
```
