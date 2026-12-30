# User Guide

User guide for the **LuminaV Optimizer** (buffer modes, mixed precision, step bounding, checkpointing, distributed training) and the **Lumina Moon Data Engine** (parallel text preprocessing, `LuneString`, `.lune` containers, tokenizers, deduplication, and resumable state tracking).

## 1. Selecting Optimizer Buffer Modes (`2`, `1`, `"T2"`, `"T1"`)

LuminaV offers four optimization modes controlled via the `buffer` argument:

```python
# Mode 1: Dual-Buffer CLM (Default)
optimizer = LuminaV(model.parameters(), buffer=2)

# Mode 2: Single-Buffer TD-CLM (Memory-Efficient)
optimizer = LuminaV(model.parameters(), buffer=1)

# Mode 3: Buffer T2 (2-Buffer, tanh-free)
optimizer = LuminaV(model.parameters(), buffer="T2")

# Mode 4: Buffer T1 (1-Buffer, tanh-free, sqrt-free, 50% Memory Savings)
optimizer = LuminaV(model.parameters(), buffer="T1")
```

### Technical Comparison

| Characteristic | Dual-Buffer CLM (`buffer=2`) | Single-Buffer TD-CLM (`buffer=1`) | Buffer T2 (`buffer="T2"`) | Buffer T1 (`buffer="T1"`) |
| :--- | :--- | :--- | :--- | :--- |
| **State Buffers** | `exp_avg` ($m$) and `exp_avg_sq` ($v$). | `exp_avg` ($m$) only. | `exp_avg` ($m$) and `exp_avg_sq` ($v$). | `exp_avg` ($m$) only. |
| **Memory Footprint (BF16, `master_weights="none"`)** | `4 B/p` state / `6 B/p` total static (`-66.7%` state+MW vs FP32-master AdamW `12 B/p` state+MW / `14 B/p` total). | `2 B/p` state / `4 B/p` total static (`-50%` state vs 2-buffer BF16; `-83.3%` vs FP32-master AdamW). | `4 B/p` state / `6 B/p` total static (`-66.7%` state+MW vs FP32-master AdamW). | `2 B/p` state / `4 B/p` total static (`-50%` state vs 2-buffer BF16; `-83.3%` vs FP32-master AdamW). |
| **Scaling & Bounds** | $\sigma _ t = \max(\sqrt{v_t}\cdot c_1 + c_2, 10^{-12})$ with one-step convex lookahead ($\hat{\beta} _ {1,t} = 1 - \beta_1^{t+1}$) and degree-(13, 6) minimax rational $\tanh$ bounding. | Triangle-inequality upper bound ($\lvert w_1 m _ {t-1} + w_2 g_t\rvert \le w_1\lvert m _ {t-1}\rvert + w_2\lvert g_t\rvert$) + $L_1$ residual damping $\mathcal{E} _ t = w_1 \lvert m _ {t-1}\rvert + w_2 \lvert g_t\rvert + \lambda\lvert d_t\rvert + \epsilon _ {\text{eff}}$ (`tanh`-free step direction; degree-(13, 6) minimax rational $\tanh$ update bounding). | Triangle-inequality upper-bound denominator (`tanh`-free) $\mathcal{E} _ t^{(\text{T2})} = w_1\lvert m _ {t-1}\rvert + w_2\lvert g_t\rvert + 0.5\lambda\lvert d_t\rvert + 0.5\lambda\sigma_t + \epsilon _ {\text{eff}}$ and rational bounds. | Triangle-inequality upper-bound denominator (`tanh`-free and `sqrt`-free) $\mathcal{E} _ t^{(\text{T1})} = w_1\lvert m _ {t-1}\rvert + w_2\lvert g_t\rvert + \lambda\lvert d_t\rvert + \epsilon _ {\text{eff}}$ and rational bounds. |
| **Typical Use Case** | General pre-training (Transformers, ViT, CNN) with second-moment variance tracking. | Memory-constrained fine-tuning (LoRA/Full) and single-buffer training. | `tanh`-free 2-buffer pre-training with wider rational bound headroom. | `tanh`-free, `sqrt`-free single-buffer training on memory-constrained hardware. |

### Hyperparameter Behavior Notes

- **Residual-damping equilibrium ($\lambda^*$)**: By the triangle inequality on convex combinations ($\lvert w_1 m _ {t-1} + w_2 g_t \rvert \le w_1\lvert m _ {t-1}\rvert + w_2\lvert g_t\rvert$, Boyd & Vandenberghe, 2004, Sec. 3.1.5), the step direction $u_t = \tilde{m}_t / \mathcal{E}_t$ stays strictly in $(-1, 1)$ for any $\lambda \ge 0$. The symmetric spike-reversal balance $\lambda^* = \frac{2(1 - \beta_1^2)^2}{4\beta_1^2 - 3}$ applies when $\beta_1 \in (\sqrt{3}/2, 1)$ (giving $\lambda^* \approx 0.3008$ at $\beta_1 = 0.9$). If you lower $\beta_1 \le \sqrt{3}/2 \approx 0.866$, tune `lam` manually because $w_1 \le 3 w_2$ changes the reversal balance.
- **T1/T2 rational bound headroom**: Rational coordinate bounds $\frac{b(b+\lvert s\rvert)s}{b(b+\lvert s\rvert)+s^2}$ approach $\pm b$ more gradually than $\tanh$, leaving a wider soft margin around moderate step sizes.
- **Cautious Weight Decay (`cautious_weight_decay=True`)**: Applies decoupled weight decay only on coordinates where `step_val * param >= 0.0`, skipping decay when the optimizer update moves a weight away from zero.
- **Rational-Tempered Variance (`variance_type="rtv"`, `variance_temper=3.0`)**: Available for 2-buffer modes (`buffer=2` and `"T2"`). Damps isolated gradient-momentum residual spikes relative to $\max(\sigma _ {\text{prev}}, \lvert m _ {\text{prev}}\rvert)$ so single outliers do not stall the adaptive denominator.
- **Rotational Pre-Conditioned Momentum (`momentum_type="rpm"`)**: Opt-in pairwise $\mathrm{SO}(2)$ Cayley rotation applied on adjacent momentum coordinate pairs $(m _ {2k}, m _ {2k+1})$ toward $(g _ {2k}, g _ {2k+1})$ with zero extra state buffers and no `sin`/`cos`/`sqrt` calls (available across all 4 buffer modes; precompiled Triton AOT binaries target `momentum_type="standard"`, so `"rpm"` runs on Triton JIT, CubeCL, Rust SIMD, eager, or scalar).

---

## 2. Mixed-Precision & Stochastic Rounding

LuminaV supports low-precision parameter updates (`torch.float16` and `torch.bfloat16`) with internal Bitwise-BF16 state promotion and stochastic rounding.

### Master Weights Configuration

The `master_weights` argument controls how the optimizer manages FP32 parameter copies:

- `"none"`: No master weights. Low-precision parameters and state accumulators are updated directly using *Stochastic Rounding* (with 16-bit states stored using Bitwise-BF16 layout when parameters are `float16`).
- `"semi"`: Maintains FP32 master weights for FP16 and BF16 parameters while keeping state accumulators (`exp_avg`, `exp_avg_sq`) in 16-bit precision to save memory.
- `"full"`: Master weights and internal state accumulators (`exp_avg`, `exp_avg_sq`) are maintained in full FP32.

```python
optimizer = LuminaV(
    model.parameters(),
    lr=1e-3,
    master_weights="full",  # Options: "none", "semi", or "full"
    stochastic_rounding=True,
)
```

### Stochastic Rounding (SR)

When parameters or momentum accumulators are stored in low precision, standard deterministic rounding (Round-to-Nearest-Even / RNE) can cause small gradient updates to round to zero (*gradient stagnation*).

LuminaV uses 32-bit MurmurHash3-style (`fmix32` variant, `0x85EB5A6B`) spatial hashing paired with 3D Weyl-Kronecker step offsets (`MATH_VERSION = "2.0.0"`), keeping spatial elements independent while bounding temporal rounding drift across parameter, momentum, and variance updates:

- The probability of rounding up is proportional to the sub-representation fractional remainder.
- Keeps per-element and cross-tensor noise uncorrelated (via MurmurHash3-style spatial hashing) while reducing step-to-step random walk drift (via 3D Weyl-Kronecker) without host-device synchronization.

### FP16 Training and `GradScaler` (Language and Vision Models)

Although LuminaV protects its internal 16-bit state buffers (`exp_avg`, `exp_avg_sq`) from underflow by storing `float16` states in a Bitwise-BF16 layout (8-bit exponent), this protection only applies **inside** `optimizer.step()`.

The forward pass and `loss.backward()` across external model layers run outside the optimizer boundary:

- **`torch.float16` (5-bit exponent)**: Normal values underflow below $2^{-14} \approx 6.10 \times 10^{-5}$ (smallest subnormal $2^{-24} \approx 5.96 \times 10^{-8}$; values below $2^{-25}$ round to zero under RNE), while values above $65504$ overflow to `Inf`. When training language models (Transformers/LLMs) or image/vision models (ViT, CNN, Diffusion) in `float16`, layer-to-layer gradients (such as gradients averaged across spatial $(B \times H \times W)$ dimensions or deep residual blocks) can underflow to `0.0` or overflow during `loss.backward()` before reaching the optimizer. Enable `torch.amp.GradScaler` when training in `float16` so gradients stay within the representable `float16` range during backpropagation.
- **`torch.bfloat16` (8-bit exponent)**: Provides the same exponent dynamic range as `float32` throughout both the model graph and the optimizer, so `GradScaler` is not needed.

```python
scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

optimizer.zero_grad(set_to_none=True)
with torch.amp.autocast("cuda", dtype=dtype):
    loss = criterion(model(inputs), targets)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### In-Backward Parameter Stepping (Opt-In)

On PyTorch >= 2.1, `optimizer.attach_in_backward()` (`luminamoon.optimizer.InBackwardController`) registers `Tensor.register_post_accumulate_grad_hook` callbacks so each trainable leaf parameter runs its `LuminaV` update as soon as its gradient finishes accumulating during `loss.backward()`, then sets `param.grad = None` when `clear_grad=True`. This lowers peak live gradient memory without changing `MATH_VERSION = "2.0.0"` update math.

```python
optimizer = LuminaV(model.parameters(), lr=3e-4, buffer="t2")
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.95)
ctrl = optimizer.attach_in_backward(clear_grad=True)

try:
    for micro in range(accum_steps - 1):
        with ctrl.accumulate():
            (criterion(model(x), y) / accum_steps).backward()
    (criterion(model(x), y) / accum_steps).backward()
    ctrl.finish_step()  # Synchronizes PyTorch LR schedulers without optimizer.step()
    scheduler.step()
finally:
    ctrl.detach()
```

Notes and limits:
- Requires PyTorch >= 2.1 autograd parameters (standalone NumPy mode raises a `RuntimeError`).
- Global gradient norm clipping (`clip_grad_norm_`) needs all parameter gradients at once and does not pair with `clear_grad=True`; use `LuminaV`'s per-parameter `bound=True`, `cautious=True`, or `variance_type="rtv"` instead.
- While attached under FSDP, `LuminaV` disables cross-rank `fsdp_sync` collectives inside per-parameter backward hooks to avoid asynchronous collective deadlocks; use the standard `loss.backward(); opt.step()` loop if full cross-rank `fsdp_sync` scalar reductions are required every step.
- Call `ctrl.refresh()` after calling `optimizer.add_param_group(...)` or unfreezing parameters (`requires_grad_(True)`).

---

## 3. Parameter Update Bounding

To limit large update steps and loss spikes, LuminaV includes parameter update bounding:

```python
optimizer = LuminaV(
    model.parameters(),
    bound=True,
    bound_type="coordinate",  # Options: 'coordinate' or 'radial'
    bound_ratio=0.05,         # Maximum update step is 5% of parameter scale
    bound_floor=1e-2,         # Floor radius f for near-zero weights
)
```

### Bounding Modes: Coordinate vs Radial

#### 1. Coordinate Bounding (`bound_type="coordinate"`, Element-Wise)
Bounds each element independently using degree-(13, 6) minimax rational hyperbolic tangent projection (`tanh_minimax_f32` in `buffer=1, 2`) or rational update bounds (`buffer="T1", "T2"`), with configurable floor radius $f = \mathrm{bound} _ {\text{floor}}$ (default `1e-2`):

$$
b_i = \mathrm{bound} _ {\text{ratio}} \cdot \sqrt{\theta_i^2 + f^2}, \qquad s _ {\text{bounded}, i} = b_i \cdot \tanh _ {\mathrm{rat}[13/6]}\left(\frac{s_i}{b_i}\right)
$$

where $s_i = \eta \cdot u _ {\text{eff}, i} \cdot \gamma_t$ is the pre-bound scaled update step. Limits sparse outliers and large gradients in embedding layers. When fine-tuning zero-initialized adapters (such as LoRA $B = 0$), $f$ controls the initial per-step bound $\mathrm{bound} _ {\text{ratio}} \cdot f$; increase `bound_floor` (or disable `bound=False` on adapter groups) if early adapter steps feel overly capped.

#### 2. Radial Bounding (`bound_type="radial"`, Per-Tensor $L_2$ Norm)
Bounds each parameter tensor's update vector norm relative to its $L_2$ parameter norm (AGC-inspired smooth per-tensor relative update bounding):

$$
R = \mathrm{bound} _ {\text{ratio}} \cdot \max(\lVert \theta \rVert_2, 1.0), \qquad r = \frac{\eta \cdot \gamma _ {\text{eff}} \lVert u _ {\text{eff}} \rVert_2}{R}, \qquad \mathrm{scale} = \frac{\tanh _ {\mathrm{rat}[13/6]}(r)}{\max(r, 10^{-8})}
$$

Preserves the direction of the per-tensor update vector without angular distortion (`T1`/`T2` replace $\tanh _ {\mathrm{rat}[13/6]}(r)/r$ with $(1 + r) / (1 + r + r^2)$).

---

## 4. Cautious Alignment Masking (`cautious=True`, Opt-In)

When `cautious=True` is enabled (opt-in since `v2.1.0`; default is `False`), the optimizer only updates parameters whose direction aligns with the current gradient:

$$
\mathrm{mask}_i = \mathbb{I}(u_i \cdot g_i > 0), \qquad \bar{m} = \max\left(\mathrm{clamp} _ {\text{min}}, \frac{1}{N}\sum _ {i=1}^N \mathrm{mask}_i\right), \qquad u _ {\text{eff}, i} = u_i \cdot \mathrm{mask}_i, \qquad \gamma = \frac{1}{\bar{m}}
$$

Dynamic scaling $\gamma = \frac{1}{\bar{m}}$ maintains effective update magnitude when a fraction of parameters is masked out. Note that on sparse-embedding language models, full-update masking can discard useful momentum and amplify gradient noise, which is why `cautious` defaults to `False` since `v2.1.0` (and leaves the default coordinate path completely free of global reductions and EMA lag).

---

## 5. Fused Single-Pass Execution

By default, `fused_single_pass=True` is enabled:

- With `v2.1.0` defaults (`cautious=False` and `bound_type="coordinate"`), no global scalar reductions are needed, so `LuminaV` runs an elementwise single-pass update directly from step 1 with zero EMA lag and zero statistics `all_reduce` under FSDP2.
- When `cautious=True` or `bound_type="radial"` is enabled, step 1 runs a two-pass reduction to initialize the scalar factors, and from step 2 onward cautious mask reduction and radial scale tracking update asynchronously via Exponential Moving Average (EMA) to avoid a separate pre-step global reduction pass.

---

## 6. Contiguous Bucket Fusion, Bounded Chunking & JIT Pre-Warmup

For GPU training on architectures with many parameter tensors (Transformers, ConvNets, YOLO, and multi-layer LoRA adapters), LuminaV provides opt-in contiguous memory coalescing and initialization-time kernel compilation:

```python
optimizer = LuminaV(
    model.parameters(),
    lr=3e-4,
    fuse_tensors=True,    # Coalesces parameters into flat 1D memory buffers
    bucket_cap_mb=500.0,  # Caps maximum contiguous chunk allocation to 500 MB
    prewarm_jit=True,     # Pre-compiles Triton launch kernels during initialization
)
```

### Behavior & Memory Limits

1. **Contiguous Bucket Fusion (`fuse_tensors=True`)**:
    - Copies parameters sharing the same `(param_group, device, dtype)` into flat 1D memory buffers (`flat_p`, `flat_m`, `flat_v`, `flat_mp`) and rebinds parameter storage and optimizer state entries as views (`flat_*[offset : offset + n].view(p.shape)`).
    - Gradients remain managed directly by PyTorch autograd (no separate `flat_g` buffer is allocated), keeping per-parameter views aligned with contiguous parameter/state memory and passing per-parameter slices into the active backend dispatcher.
    - **Workload Guidance**: Contiguous fusion improves DRAM/TLB memory locality on **Vision and Image models** (CNN, ViT, ConvNeXt) with many small fragmented layers (on GPU, updates still dispatch per-slice via the multi-tensor kernel). It is **not recommended for Large Language Models (LLMs)** or distributed FSDP sharding, where individual matrix blocks are already large enough to saturate the GPU and contiguous coalescing increases transient peak memory overhead.

2. **Bounded Bucket Chunking (`bucket_cap_mb=500.0`)**:
    - Automatically partitions large parameter collections into deterministic bucket chunks capped at `bucket_cap_mb` (default 500 MB). Large individual layers exceeding `bucket_cap_mb` (e.g. large vocabulary embedding matrices) are isolated into dedicated single-tensor buckets.
    - **Sequential In-Place Migration**: Parameter storage is copied into the contiguous chunk slice-by-slice with immediate source buffer dereferencing (`del old_data`) and garbage collection (`gc.collect()`). Peak transient initialization memory overhead stays at or below `bucket_cap_mb` (default 500 MB) for multi-tensor buckets (or the size of a single tensor exceeding `bucket_cap_mb`).

3. **Triton JIT Pre-Warmup (`prewarm_jit=True`)**:
    - Pre-compiles active Triton launch kernels ahead of the first training step during optimizer `__init__` using 64-element dummy buffers (`lr=0.0`) across Step 1 (two-pass) and Step 2+ (fused single-pass + post-step EMA) paths.
    - **Decoupled State Lookup**: State isolation via `self.state.get(p)` ensures that dummy warmup buffers do not pollute user-visible state dictionaries.

4. **Protective Configuration Warnings**:
    - **DTensor Bucket Guard**: When `fuse_tensors=True` encounters FSDP2 `DTensor` parameters, `LuminaV` skips coalescing those sharded parameters and emits a warning so `DTensor` placements remain intact.
    - **Un-fused Bucket Cap Warning**: If `bucket_cap_mb` is set to a non-default value (`!= 500.0`) or specified in a parameter group while `fuse_tensors=False`, LuminaV emits a `UserWarning` clarifying that chunk bounding only applies to coalesced buffers.
    - **Distributed FSDP Guard**: If `fsdp_sync=True` is enabled when `torch.distributed` is unavailable or uninitialized, a `logger.warning` is emitted and `fsdp_sync` falls back to `False` (local reduction mode).

---

## 7. State Checkpointing (`state_dict` & `load_state_dict`)

LuminaV provides serialization support for PyTorch and standalone NumPy:

```python
checkpoint = {
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
}
torch.save(checkpoint, "checkpoint.pt")

loaded_checkpoint = torch.load("checkpoint.pt", weights_only=True)
model.load_state_dict(loaded_checkpoint["model_state"])
optimizer.load_state_dict(loaded_checkpoint["optimizer_state"])
```

> **Note**: Transient scratch buffers (such as `p_contig`, `_plan`, and `_contig_step`) are automatically stripped during `state_dict()` serialization to produce compact checkpoints. Active setup metadata, hyperparameter sources, and backend benchmark results are persisted under `state_dict()["luminav_tuning"]` using pure JSON/`weights_only=True`-safe primitives while resetting host-local `execution="auto"` caches on load so cross-machine checkpoints re-benchmark on the new hardware.

---

## 8. Distributed Training (`FSDP1`, `FSDP2` / `DTensor`, `HSDP`, `DDP`)

For **sharded** distributed training with PyTorch FSDP1, FSDP2 (`DTensor`), or HSDP (2D device mesh), enable `fsdp_sync=True`:

```python
optimizer = LuminaV(
    model.parameters(),
    lr=3e-4,
    fsdp_sync=True,  # Synchronizes reduction scalars and SR shard offsets across sharded ranks
    cautious=True,   # Opt-in mode that uses cross-rank scalar sync (default is False)
    bound=True,
    bound_type="radial",  # Opt-in mode that uses cross-rank scalar sync (default is "coordinate")
)
```

When `fsdp_sync=True`:

- Global reductions for `mask.sum()`, $\lVert u\rVert_2^2$, and $\lVert\theta\rVert_2^2$ are batched into a single collective `all_reduce` over the active process group when `cautious=True` or `bound_type="radial"` (under default `cautious=False` + `bound_type="coordinate"`, no statistics `all_reduce` runs; only 1x per-group metadata `all_reduce(MAX)` runs in `opt.step()` to guard asymmetric `None` gradients).
- Local analytic `DTensor` shard offsets keep stateless stochastic rounding bit-identical to 1-GPU execution under `Shard(0)` (`fully_shard` default / `FlatParameter`); `Shard(-1)` on 2D/3D tensors produces valid disjoint per-rank PRNG streams rather than 1-GPU flat-index parity.
- Empty shards across ranks are handled deterministically without stalling collective barriers.
- If `fuse_tensors=True` is combined with `DTensor` parameters, LuminaV skips bucket coalescing for those sharded tensors and emits a warning.

For standard **replicated DDP** (`DistributedDataParallel`), leave `fsdp_sync=False` (the default): every rank already holds full parameters and averaged gradients, so local statistics are already global and stateless stochastic rounding stays identical across ranks without extra collectives. Enabling `fsdp_sync=True` on plain tensors across multiple ranks emits a one-time `UserWarning` (silence with `LUMINAMOON_SUPPRESS_WARNINGS=1` when intentionally using FSDP1 `use_orig_params=True`).

### DeepSpeed ZeRO (`Stage 1`, `Stage 2`, `Stage 3`, and `ZeRO-Offload`)

`LuminaV` subclasses `torch.optim.Optimizer`, so it can be passed directly to `deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)`. Because DeepSpeed blocks custom optimizers outside its built-in whitelist by default, include these two configuration flags in `ds_config`:

```json
{
  "zero_optimization": {
    "stage": 2
  },
  "zero_allow_untested_optimizer": true,
  "zero_force_ds_cpu_optimizer": false
}
```

- Set `"zero_allow_untested_optimizer": true` for ZeRO Stage 1, 2, or 3 with `LuminaV`.
- Set `"zero_force_ds_cpu_optimizer": false` only when enabling `offload_optimizer` to CPU without `DeepSpeedCPUAdam`.
- Keep `fsdp_sync=False` unless you intentionally want cross-rank EMA synchronization on sharded parameters.

---

## 9. `DataPipeline` & Packed `TokenBatch`

`DataPipeline` is the primary entrypoint in `luminamoon.data`. It combines multi-source mixing, rank/worker sharding, text curation (`quality="pretraining"` or `"fineweb"`), document-isolated sequence packing (`best_fit`, `concat`, `pad`, `continue` with optional `overlap`, `position_mode`, `cont_token_id`, `carry_boundary_label`, and per-token `loss_mask`), and resumable checkpointing:

```python
from luminamoon.data import DataPipeline

pipe = DataPipeline(
    source=raw_dataset,
    tokenizer=my_tokenizer,
    batch_size=4,
    seq_len=2048,
    packing="best_fit",
    quality="pretraining",
    dedup="exact",                # 128-bit XXH3-128 with O(delta) append-only LMWL v2 WAL
    mask_pii=True,
    checkpoint="./cache/train",   # Persists .state.json + .dedup
)

for batch in pipe:
    attn_mask = batch.causal_doc_mask()
    # Forward / backward / optimizer.step() ...
    pipe.commit()

# Multi-epoch training (for datasets without cross-epoch dedup)
pipe.set_epoch(1)
```

> **Causal Label Alignment (`shift_labels` & `as_hf_inputs()`)**: By default (`shift_labels=True`), `TokenBatch.labels` is already shifted by 1 token (`labels[:, t]` holds `input_ids[:, t + 1]`, with `ignore_index=-100` at packed document boundaries). Pass `(hidden, batch.labels)` directly to `LinearCrossEntropy` without slicing `labels[:, 1:]`. When passing batches to models that shift labels internally (such as Hugging Face `AutoModelForCausalLM`), set `shift_labels=False` on `DataPipeline` or call `batch.as_hf_inputs()` so packed document boundaries remain masked in `labels` without double-shifting (for `mode="continue"` with `overlap >= 1`, prefer `shift_labels=False` directly so chunk-boundary transitions are preserved). You can verify alignment at step 0 with `verify_causal_label_alignment(batch.input_ids, batch.labels)`.

For reproducible streaming splits without storing preprocessed memmaps on disk, `HashPinFilter` records and replays 16-byte-per-document 128-bit manifests (`LMPN`, using `XXH3-128` via the Rust extension or `BLAKE2b-128` in the pure-Python fallback) directly via `DataPipeline(..., filter_fn=...)`. Because `DataPipeline` runs `filter_fn` on text after `clean` and `mask_pii`, keep the same `clean` and `mask_pii` settings across record and replay runs. Note that `mode="record"` stops accepting documents after `max_docs` without terminating an unbounded source stream (and `packing="best_fit"` buffers up to `pack_window` before flushing), so record validation pins with `tokenizer=None, batch_size=1` until `val_pins.is_complete` is `True` (or pass a bounded source):

```python
from luminamoon.data import DataPipeline, HashPinFilter

# First run: record hash-disjoint validation and training pin manifests with identical curation
# Pass explicit rank=0, world_size=1 when recording a global manifest under torchrun.
val_pins = HashPinFilter(mode="record", max_docs=256, path="./cache/val_pins.lmpn")
for _ in DataPipeline(raw_stream, tokenizer=None, batch_size=1, dedup=None, rank=0, world_size=1, filter_fn=val_pins):
    if val_pins.is_complete:
        break
val_pins.save()

train_pins = HashPinFilter(mode="record", exclude_path="./cache/val_pins.lmpn", path="./cache/train_pins.lmpn")
for batch in DataPipeline(bounded_train_stream, tokenizer=tok, rank=0, world_size=1, filter_fn=train_pins):
    pass
train_pins.save()

# Subsequent runs / baselines: replay the pinned validation and training splits
val_replay = HashPinFilter.load("./cache/val_pins.lmpn")
train_replay = HashPinFilter.load("./cache/train_pins.lmpn", exclude_path="./cache/val_pins.lmpn")
# Check val_replay.missing_count after replay to detect missing upstream documents.
```

For lower-level batch text curation without tokenization or packing, `FusedPipeline` runs cleaning, quality filtering, and deduplication in one Rust Rayon pass and returns a `LuneString` (`StringTensor` remains a deprecated alias until `2.5.0`):

```python
from luminamoon.data import FusedPipeline, StreamDeduplicator

pipeline = FusedPipeline(
    trim_whitespace=True,
    normalize_newlines=True,
    filter_quality=True,
    min_chars=10,
    min_entropy=2.0,
    max_repetition_ratio=0.3,
    deduplicator=StreamDeduplicator(),
    commit_dedup=True,
)

raw_texts = ["  Sample training text line\r\n", "Repeated text block..."]
tensor = pipeline(raw_texts)
arrow_array = tensor.to_arrow()    # Arrow C-Data Interface (__arrow_c_array__)
polars_series = tensor.to_polars() # Requires pip install "luminamoon[data]"
```

---

## 10. Resumable State Tracking & 256-Byte `LMDL v2` Checkpoints

For custom streaming loops outside `DataPipeline`, `StateTracker` provides 256-byte dual-slot Ping-Pong checkpoints (`LMDL v2`) with IEEE CRC32 validation and `consumed_tokens` tracking:

```python
from luminamoon.data import StateTracker

tracker = StateTracker("./cache/train_checkpoint.meta")
tracker.consumed_tokens = 131072
tracker.update(
    shard_id=1,
    byte_offset=4096,
    row_offset_in_page=32,
    global_row_idx=28800,
    batch_id=450,
)
coord = tracker.commit(batch_id=450)

resume_coord = tracker.read()
print(f"Resuming from Shard {resume_coord.shard_id}, Global Row {resume_coord.global_row_idx}")
```

For PyTorch `DataLoader` integration, export a pipeline's curation stages with `pipe.as_collate_fn()` or use `create_resumable_collate`:

```python
from luminamoon.data import create_resumable_collate

# Reuses `pipeline` (FusedPipeline) configured in Section 9 above
collate_fn = create_resumable_collate(
    fused_pipeline=pipeline,
    return_lune_string=True,
)
```

---

## 11. Fuzzy Deduplication & PII Sanitization (`MinHashDeduplicator` & `PIIMasker`)

Beyond exact 128-bit `XXH3-128` hashing, `luminamoon.data` provides Densified One-Permutation Hashing MinHash LSH (Shrivastava, ICML 2017; Broder, 1997) for near-duplicate filtering and code-safe PII redaction:

```python
from luminamoon.data import MinHashDeduplicator, PIIMasker, jaccard_similarity

# 1. Fuzzy near-duplicate shingling with Densified OPH MinHash LSH
minhash = MinHashDeduplicator(threshold=0.8, k_shingle=5, num_perm=64)
doc_a = "Numerical optimization library with SIMD vectorization."
doc_b = "Numerical optimization library with AVX vectorization."

is_unique_a = minhash.is_unique(doc_a)
similarity = jaccard_similarity(doc_a, doc_b, k_shingle=5, num_perm=64)
print(f"Estimated Jaccard Similarity: {similarity:.2f}")

# 2. Code-safe PII masking (strict boundaries + Luhn card check)
masker = PIIMasker()
cleaned = masker.mask("Contact support at admin@example.com with key sk-1234567890abcdef123456")
print(cleaned)  # "Contact support at [EMAIL] with key [API_KEY]"
```

---

## 12. `.lune` Containers, `LuneImage`, Tokenizers & Distributed Prefetching

In `v2.1.4`, `luminamoon.data` adds seekable binary `.lune` containers (`LuneWriter`, `LuneReader`, `is_lune_file`), contiguous RGB image batches (`LuneImage`), Rust/Python tokenizers (`FastBPETokenizer` with SuperBPE and linear-time `BacktrackBpe`, plus `UnigramTokenizer`), device-ready `PackedByteTensor`, dual-stage `PreTensorPrefetcher`, and `DistributedShardPlanner`:

```python
import numpy as np
from luminamoon.data import (
    DistributedShardPlanner,
    FastBPETokenizer,
    LuneImage,
    LuneReader,
    LuneString,
    LuneWriter,
    PackedByteTensor,
    PreTensorPrefetcher,
    ShardDescriptor,
    UnigramTokenizer,
)

ls = LuneString.from_list(["Lumina Moon data container.", "Second training sample."])
with LuneWriter("./cache/shard_0.lune", modality="text", codec="lz4") as writer:
    writer.write_text_block(ls)
reader = LuneReader.open("./cache/shard_0.lune")
restored = reader.read_text_block(0)

images = LuneImage.from_numpy(np.zeros((2, 64, 64, 3), dtype=np.uint8))
pbt = PackedByteTensor.from_lune_string(ls)

bpe = FastBPETokenizer.train(ls, vocab_size=512, min_frequency=1)
flat_ids, offsets = bpe.encode_batch_to_numpy(ls)
uni = UnigramTokenizer.train(ls, vocab_size=300)

planner = DistributedShardPlanner([ShardDescriptor(uri="./cache/shard_0.lune", num_blocks=1, total_rows=2)], rank=0, world_size=1)
prefetcher = PreTensorPrefetcher(iter([{"tokens": flat_ids}]), device="cpu", prefetch_ram=2, prefetch_gpu=1)
```
