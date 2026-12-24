# Technical Q&A

Oh, look who came back for the technical cards... Alright then, let's lay everything out on the table: drop-in usage, `LuminaV`, `AutoTune`, `execution="auto"`, day-1 troubleshooting, `fsdp_sync`, `HashPinFilter`, and all the little traps that usually trip people up on run one. Plain talk, zero sales pitch, promise...

*(Looking for who built this, licensing, funding, or general project notes instead? Check the [General Q&A](../README.md).)*

**Quick Jump:**

- [Drop-In, Buffer Modes, and Precision (`LuminaV`)](#drop-in-buffer-modes-and-precision-luminav)
- [`AutoTune`, `execution="auto"`, and Diagnostics](#autotune-executionauto-and-diagnostics)
- [Day-1 Troubleshooting](#day-1-troubleshooting)
- [Memory, Distributed Training, and Ecosystem](#memory-distributed-training-and-ecosystem)
- [Data Engine (`DataPipeline`, Labels, and `HashPinFilter`)](#data-engine-datapipeline-labels-and-hashpinfilter)
- [`luminamoon.nn` (Ra-Family) and Hardware](#luminamoonnn-ra-family-and-hardware)

---

## Drop-In, Buffer Modes, and Precision (`LuminaV`)

### How much code changes, and can I switch back to `AdamW` later?

Usually just one line for the optimizer constructor, and there is zero model lock-in:

```python
from luminamoon import LuminaV

# Drop-in replacement for torch.optim.AdamW
opt = LuminaV(model.parameters(), lr=3e-4, weight_decay=0.08)
```

Your model weights stay standard PyTorch tensors. Any `model.state_dict()` or Hugging Face checkpoint saved during a `LuminaV` run loads directly into vLLM, Hugging Face, or a plain `AdamW` training loop without needing `luminamoon` installed. Standard `param_groups` (such as `weight_decay=0.0` on norms and biases) and standard `torch.optim.lr_scheduler` classes work the same way as `AdamW`.

### Which `buffer` mode should I pick (`2`, `1`, `"T2"`, or `"T1"`)?

Honestly? Start with the default **`buffer=2`** (or **`buffer="T2"`** if you want rational bounds), check how your loss curve compares against your usual baseline, and only switch to **`buffer=1`** or **`"T1"`** when optimizer state VRAM starts pinching.

All four modes share `MATH_VERSION = "2.0.0"` (lowercase `"t2"`/`"t1"` are accepted too):

| Mode | Full Name | State Buffers | State VRAM (16-bit, `master_weights="none"`) | `tanh` / `sqrt` | Good Starting Point For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`buffer=2`** *(default)* | Dual-Buffer CLM (Convex Lookahead Momentum) | `exp_avg` ($m$), `exp_avg_sq` ($v$) | `4 B/param` | Minimax rational `tanh` + `sqrt` | General pre-training and baseline checks |
| **`buffer=1`** | Single-Buffer TD-CLM (Triangle-Damped CLM) | `exp_avg` ($m$) only | `2 B/param` (-50%) | Minimax rational `tanh` (no variance `sqrt`; coord bound uses `sqrt`) | Memory-tight training and fine-tuning |
| **`buffer="T2"`** | 2-Buffer Triangle Family | `exp_avg` ($m$), `exp_avg_sq` ($v$) | `4 B/param` | `tanh`-free (keeps `sqrt` on $v$) | `tanh`-free pre-training with wider rational bound headroom |
| **`buffer="T1"`** | 1-Buffer Triangle Family | `exp_avg` ($m$) only | `2 B/param` (-50%) | `tanh`-free and `sqrt`-free | Single-buffer memory savings with rational bounds |

Under the hood, `buffer=2` uses one-step convex lookahead ($\hat{\beta} _ {1,t} = 1 - \beta_1^{t+1}$) with degree-(13, 6) minimax rational $\tanh$; `buffer=1` replaces $v$ via the triangle-inequality upper-bound denominator plus an $L_1$ gradient-momentum residual damping penalty $\lambda \lvert g_t - m _ {t-1} \rvert$ (`lam=0.3`); `buffer="T2"` blends $0.5\lambda\lvert d_t \rvert + 0.5\lambda\sigma_t$ ($\sigma_t = \sqrt{\max(v_t, 0)/\hat{\beta} _ {2,t}}$) with rational bounds; and `buffer="T1"` pairs the triangle-inequality upper-bound denominator with rational bounds.

### How does `master_weights` work (`"none"`, `"semi"`, `"full"`)?

Simple question: how much extra FP32 memory do you want to spend per 16-bit (`bfloat16`/`float16`) parameter?

| `master_weights` | Master Copy | Optimizer States | State + Master Bytes/Param (`1`/`"T1"` vs `2`/`"T2"`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`"none"`** *(default)* | None | 16-bit (`Bitwise-BF16` for FP16) | `2 B/p` vs `4 B/p` | Uses MurmurHash3-style + 3D Weyl-Kronecker stochastic rounding so small updates don't stagnate |
| **`"semi"`** | FP32 (`+4 B/p`) | 16-bit (`Bitwise-BF16` for FP16) | `6 B/p` vs `8 B/p` | Keeps FP32 master weights while saving state memory |
| **`"full"`** | FP32 (`+4 B/p`) | FP32 (`4 B/p` or `8 B/p`) | `8 B/p` vs `12 B/p` | Closest to classic FP32-master mixed precision (12 B/p matches standard `AdamW`) |

For `float16` parameters under `"none"` or `"semi"`, `LuminaV` stores optimizer states using **Bitwise-BF16** bit patterns inside the existing 16-bit containers so they keep an 8-bit exponent range without extra memory.

### Do I need to change LR, clip gradients, or use `GradScaler`?

Let's go through those three one by one:

- **Learning rate:** `LuminaV` defaults to `lr=3.0e-4` and `weight_decay=8.0e-2`. Starting near your existing `AdamW` learning rate, or letting `AutoTune(model, loss_fn=...)` run a short probe, usually gets you into the right neighborhood, though the sweet spot still depends on model width, batch size, and schedule.
- **Gradient clipping:** `bound=True` (`bound_type="coordinate"`, `bound_ratio=0.05`, `bound_floor=1e-2`) already caps per-step update sizes internally (and you can also opt into `cautious=True` if you want sign-aligned masking—default changed to `False` in `v2.1.0`). Keeping `clip_grad_norm_` works in normal `opt.step()` loops if your script expects it, though it isn't required for basic spike protection (and global `clip_grad_norm_` cannot pair with `attach_in_backward(clear_grad=True)`).
- **`GradScaler`:** Skip it for **BF16** (its 8-bit exponent matches FP32 dynamic range across forward, backward, and optimizer). For **FP16** with `torch.amp.autocast("cuda", dtype=torch.float16)`, yes, keep `torch.amp.GradScaler("cuda")`. Bitwise-BF16 state protection only happens inside `optimizer.step()`, so `GradScaler` is still needed to prevent gradients from underflowing or overflowing during `loss.backward()`.

### What do `rtv`, `rpm`, `cautious_weight_decay`, and `bound_type` do?

All of these are opt-in knobs; leave them on defaults unless you want their specific behavior:

- **`variance_type="rtv"`** (default `"standard"`): *Rational-Tempered Variance*, available on 2-buffer modes (`buffer=2` and `"T2"`). After step 1, it rationally damps isolated gradient-momentum residual spikes relative to `variance_temper` (default `3.0`) $\times \max(\sigma _ {\text{prev}}, \lvert m _ {\text{prev}} \rvert)$ so single outliers don't stall the denominator.
- **`momentum_type="rpm"`** (default `"standard"`): *Rotational Pre-Conditioned Momentum*, an opt-in pairwise Cayley rotation applied on adjacent momentum coordinates.
- **`cautious_weight_decay=True`** (default `False`): Applies decoupled weight decay only on coordinates where `step_val * param >= 0.0`, skipping decay when the optimizer update moves a weight away from zero.
- **`bound_type`** (default `"coordinate"`): `"coordinate"` bounds each element independently (element-wise) relative to parameter magnitude with floor radius `bound_floor=1e-2`; `"radial"` applies AGC-inspired smooth per-tensor $L_2$-norm relative update bounding without angular distortion.

### How do `fused_single_pass`, `fuse_tensors`, and `prewarm_jit` affect speed?

Short version: the defaults already turn on the safe speedups for you, except `fuse_tensors`, which is picky about model shape:

- **`fused_single_pass=True` (default):** With `v2.1.0` defaults (`cautious=False` and `bound_type="coordinate"`), no global scalar reductions are needed, so `LuminaV` runs an elementwise single-pass update directly from step 1 with zero EMA lag. When `cautious=True` or `bound_type="radial"` is enabled, it runs step 1 as two-pass to compute initial cautious/bound scalars, then from step 2 onward blends updates with internal EMA tracking of those scalars (`ema_decay="auto"` sets `0.95` for `buffer=1`/`"T1"` and `0.80` for `buffer=2`/`"T2"`; this tracks internal optimizer statistics, not Polyak model-weight EMA).
- **`fuse_tensors=True` (default `False`):** Packs compatible parameter groups into contiguous flat 1D buckets capped by `bucket_cap_mb=500.0` to improve DRAM/TLB memory locality on **Vision/Image models** (CNN, ViT, ConvNeXt) with many small fragmented layers (on GPU, updates still dispatch per-slice via the multi-tensor kernel). It is **not recommended for large LLMs or FSDP sharding** (on FSDP2 `DTensor`, it skips coalescing and emits a warning). Setting a non-default `bucket_cap_mb` while `fuse_tensors=False` emits a `UserWarning`.
- **`prewarm_jit=True` (default):** Pre-compiles active Triton kernels during `__init__` using tiny 64-element dummy buffers (`lr=0.0`) so JIT compilation happens up front instead of stalling step 1.

---

## `AutoTune`, `execution="auto"`, and Diagnostics

### What does `execution="auto"` pick, and when should I set a backend?

Leave `execution="auto"` unless you're benchmarking or pinning a kernel on purpose. `LuminaV` accepts `("auto", "triton", "cubecl", "simd", "eager", "scalar")`:

- **`execution="auto"` (default):** On the first step (unless already resolved via `AutoTune`), `LuminaV` micro-benchmarks available working backends on your model's shapes and device, caches the winner, and routes to the fastest verified path:

    - On **CUDA / XPU tensors**: probes Triton JIT with a 16-element micro-kernel, uses fused Triton kernels when available, and falls back to PyTorch `eager` if Triton isn't usable.
    - On **CPU / NumPy tensors**: uses the Rust extension when installed, offloading large host tensors (`>= 16,384` elements by default) to Triton AOT or CubeCL if available, otherwise running Rust SIMD (`AVX-512` / `AVX2+FMA` / `ARM64 NEON`), and falling back to PyTorch `eager` or NumPy on the pure-Python wheel.
    - On `load_state_dict()`, host-local `execution="auto"` resolution resets automatically so checkpoints moved to different hardware re-benchmark on the new device.

- **Explicit backends (`"triton"`, `"cubecl"`, `"simd"`, `"eager"`, `"scalar"`):**

    - `"triton"` and `"cubecl"` fail fast with a `RuntimeError` and OS-specific install hints when unavailable (the one exception is `execution="triton"` under `torch.use_deterministic_algorithms(True)`, which logs a warning and routes to `"eager"`).
    - `"simd"` and `"scalar"` do not raise `RuntimeError`: they log a notice and fall back to `"eager"` on PyTorch GPU tensors, or to `"eager"` / `"numpy"` on the pure-Python wheel.

### How does `AutoTune` work (Mode 1 vs Mode 2), and is it safe?

Hmm... think of `AutoTune` (`from luminamoon import AutoTune`) as handling the pre-flight setup before step 1:

- **Mode 1 (`AutoTune(model)`):** Profiles parameter shapes, dtypes, and free VRAM (`memory_priority="balanced"`) to suggest starting hyperparameters (`[prior]`), then runs a cached backend micro-benchmark (`steps=7`, timing only the last `measure_last=2`) to pick `execution` and `fuse_tensors` before step 1.
- **Mode 2 (`AutoTune(model, loss_fn=...)`):** Adds short trial steps across candidate LR multipliers (`lr_multipliers=(0.25, 0.5, 1.0, 2.0, 4.0)`) against your real `loss_fn` to pick an empirical learning rate and variance mode (`[empirical]`). If free VRAM is too low to snapshot safely, it skips the empirical probe and logs the reason in `tune.notes`.

And no, it won't leave dirty fingerprints on your model. Mode 2 snapshots and restores parameters, module buffers (such as `BatchNorm` running stats), gradients, `training` mode, and CPU/CUDA RNG states before returning. Any keyword arguments you pass explicitly to `AutoTune(...)` or `LuminaV(..., tuning=tune)` always override tuned suggestions, and effective settings are saved under `opt.state_dict()["luminav_tuning"]` (`weights_only=True`-safe).

### Can I use `AutoTune` with plain `torch.optim.AdamW` too?

Yep! Pass `optimizer_cls=torch.optim.AdamW` (or `SGD`, etc.) and construct through `tune.build(...)` or `tune.for_optimizer(cls)`:

```python
import torch
from luminamoon import AutoTune

tune = AutoTune(model, loss_fn=loss_fn, optimizer_cls=torch.optim.AdamW)
opt = tune.build(torch.optim.AdamW, model.parameters())
```

Any `LuminaV`-only keys are filtered out automatically when constructing an external PyTorch optimizer.

### How do I check which backend ran, or set up Triton?

No need to guess in the dark, you can inspect everything from Python or your terminal:

- **In Python:** Read `opt.last_backend`, `opt.resolved_execution`, `opt.tuning_info`, and `opt.benchmark_results`, or call `LuminaV.detect_hardware()` and `LuminaV.probe_backends()`.
- **From your terminal:** Run `luminamoon doctor` (or `luminamoon doctor --benchmark`) to probe PyTorch, Triton JIT (running a live 16-element kernel), Rust SIMD ISA, Triton AOT, CubeCL, NumPy, and Data Engine SIMD in one pass.
- **Installing Triton:** Run `luminamoon setup triton` (supports `--dry-run` / `--yes`) or `pip install "luminamoon[gpu]"`. On Windows, upstream `triton` doesn't ship official wheels, so `luminamoon` recommends `triton-windows` paired with Visual Studio C++ Build Tools (`cl.exe`).

---

## Day-1 Troubleshooting

### Something looks off on run one (NaN, slow step 1, OOM, or flat LoRA). What do I check first?

Here's the quick symptom-to-fix table before you spend an hour staring at logs:

| Symptom | First Thing to Check | Quick Fix |
| :--- | :--- | :--- |
| **Loss is `NaN` or explodes** | Training in `float16` without `GradScaler`, HF label double-shift, or LR too aggressive | Enable `torch.amp.GradScaler("cuda")` for FP16; verify labels with `verify_causal_label_alignment()`; try `variance_type="rtv"` or `master_weights="semi"` |
| **`__init__` or step 1 pauses 15 to 60s** | First-time Triton JIT compile (`prewarm_jit=True` in `__init__`) plus `execution="auto"` step-1 micro-benchmark | Normal on cold cache; later steps and runs hit Triton's disk cache. Pass `tuning=AutoTune(model)` or explicit `execution="triton"` to skip the step-1 benchmark |
| **Step time is slower than `AdamW`** | `execution="auto"` fell back to `"eager"` (missing Triton, Windows without `triton-windows`, or `torch.use_deterministic_algorithms(True)`) | Print `opt.last_backend` and run `luminamoon doctor` |
| **Still OOM even with `buffer=1`** | Activations/logits dominate VRAM, `AutoTune(loss_fn=...)` snapshot is tight, or `fuse_tensors=True` on an LLM | Turn off `fuse_tensors` on LLMs, try `opt.attach_in_backward(clear_grad=True)`, or use chunked `LinearCrossEntropy` for large vocabularies |
| **LoRA / zero-init adapter learns slowly** | Zero-initialized weights (like LoRA $B = 0$) start inside coordinate `bound_floor=1e-2` | Raise `bound_floor` or put adapter params in a param group with `bound=False` |

---

## Memory, Distributed Training, and Ecosystem

### How does `attach_in_backward()` work with accumulation and schedulers?

Instead of holding every gradient in VRAM until `loss.backward()` finishes, `attach_in_backward()` updates each leaf parameter and frees `param.grad = None` the moment its gradient is ready (PyTorch >= 2.1, identical `MATH_VERSION = "2.0.0"` math):

```python
ctrl = opt.attach_in_backward(clear_grad=True)
try:
    for _ in range(accum_steps - 1):
        with ctrl.accumulate():
            (loss_fn() / accum_steps).backward()
    (loss_fn() / accum_steps).backward()  # hooks update & clear grads here
    ctrl.finish_step()
    scheduler.step()
finally:
    ctrl.detach()
```

A few small rules to keep in mind:

- **Don't replace `ctrl.finish_step()` with `opt.step()`:** With `clear_grad=True`, `opt.step()` is a silent no-op because gradients were already cleared; with `clear_grad=False`, `opt.step()` applies a second update and emits a double-step `UserWarning`.
- **Dynamic parameter changes:** Call `ctrl.refresh()` after `opt.add_param_group(...)` or unfreezing parameters (`requires_grad_(True)`).
- **Global clipping & notice:** Global `clip_grad_norm_` needs all gradients alive at once and doesn't pair with `clear_grad=True` (use `bound=True`, `cautious=True`, or `variance_type="rtv"` instead). Pass `warn=False` or set `LUMINAMOON_SUPPRESS_WARNINGS=1` to silence the one-time reminder.

### Why does `fsdp_sync=True` warn on DDP, and when should it be `True`?

Easy rule of thumb, so you don't mix these two up:

- **Standard replicated `DDP` (`DistributedDataParallel`):** Keep **`fsdp_sync=False` (default)**. Every rank already holds full parameters and averaged gradients after backward, so extra per-tensor scalar all-reduces add unnecessary collective overhead. Enabling `fsdp_sync=True` on plain (non-sharded) tensors with `world_size > 1` emits a one-time `UserWarning` (silence with `LUMINAMOON_SUPPRESS_WARNINGS=1` if intentionally using FSDP1 `use_orig_params=True`).
- **Sharded `FSDP1` (`FlatParameter`), `FSDP2` (`DTensor`), and `HSDP`:** Set **`fsdp_sync=True`**. Because each rank owns only a local shard, `fsdp_sync=True` batches global reduction scalars (`mask.sum()`, $\lVert u \rVert_2^2$, $\lVert \theta \rVert_2^2$), handles asymmetric `grad=None` / empty shards deterministically, and aligns global stochastic-rounding shard offsets across the mesh.

### How does Stochastic Rounding stay in sync across DDP and FSDP2 ranks?

Because it doesn't touch stateful `torch.rand` streams that can drift across ranks. `LuminaV` generates rounding noise from a **stateless MurmurHash3-style + 3D Weyl-Kronecker counter PRNG** keyed by `(seed, step, param_index, global_element_offset)`:

- Under **DDP**, every rank computes identical element indices and lands on identical rounded 16-bit weights without broadcasting RNG state.
- Under **FSDP2**, `LuminaV` extracts each shard's global element offset so `Shard(0)` (`fully_shard` default) `DTensor` updates match unsharded single-GPU stochastic rounding element-for-element (`Shard(-1)` on 2D/3D tensors uses disjoint per-rank PRNG streams rather than 1-GPU flat-index parity).

### Does `LuminaV` work with `torch.compile`, CUDA Graphs, checkpoints, and HF `Trainer` / `Accelerate`?

Yes across the board, with the usual sharp edges already guarded:

- **`torch.compile` & CUDA Graphs:** Supported across `LuminaV` and `luminamoon.nn` (including `ReversibleDKDStack` and `fullgraph=True` on core NN modules), and `LuminaV` guards multi-tensor host-pointer packing during CUDA Graph capture.
- **Checkpoints (`state_dict()`):** `weights_only=True`-safe, strips transient hardware staging buffers automatically, preserves FP16 Bitwise-BF16 state tags, resets single-pass scratchpad accumulators, converts state containers when you update `buffer` or `master_weights` in `param_groups` (inside `state_dict` before load, or on `opt.param_groups` after load), and resumes bit-for-bit optimizer trajectories on the same hardware and backend across FP32, BF16, and FP16.
- **Ecosystem harnesses (`Accelerate`, HF `Trainer`, `PEFT`/LoRA, DeepSpeed ZeRO):** Because `LuminaV` subclasses `torch.optim.Optimizer`, you can pass it directly to Hugging Face `Accelerate`, `Trainer(..., optimizers=(opt, scheduler))`, or DeepSpeed ZeRO Stage 1, 2, and 3 (verified on 2x T4 with DeepSpeed 0.20.2). For `PEFT`/LoRA adapters with zero-initialized weights, remember the `bound_floor` tip above.

### Why does DeepSpeed ZeRO reject `LuminaV` by default?

DeepSpeed restricts ZeRO to its built-in optimizer whitelist (`Adam`, `AdamW`, `SGD`, etc.) unless you explicitly allow custom `torch.optim.Optimizer` subclasses in your DeepSpeed config:

```json
{
  "zero_optimization": { "stage": 2 },
  "zero_allow_untested_optimizer": true
}
```

- **ZeRO Stage 1, 2, and 3 (GPU):** Set `"zero_allow_untested_optimizer": true` and leave `fsdp_sync=False` on `LuminaV`.
- **ZeRO-Offload (CPU):** DeepSpeed also requires `"zero_force_ds_cpu_optimizer": false` for custom CPU optimizers and warns about slower offload performance compared to `DeepSpeedCPUAdam`; prefer GPU ZeRO Stage 1–3 or PyTorch FSDP2 for `LuminaV`.

---

## Data Engine (`DataPipeline`, Labels, and `HashPinFilter`)

### Why does Hugging Face causal LM loss look wrong with `DataPipeline`?

Aha, classic trap, and definitely worth catching at step 0!

By default, `DataPipeline` and `SequencePacker` set **`shift_labels=True`**: `batch.labels[:, t]` is already `input_ids[:, t + 1]` (with `ignore_index=-100` at packed document boundaries), which lines up directly with custom cross-entropy loops like `LinearCrossEntropy(hidden, batch.labels)`.

Hugging Face causal LM models (`AutoModelForCausalLM(...)(input_ids=..., labels=...)`) shift labels **internally** (`logits[:, :-1]` vs `labels[:, 1:]`). Handing them pre-shifted labels triggers a **double shift** (predicting token $t + 2$ from position $t$).

Two painless fixes:

```python
# Option 1 (simplest for HF, and preferred for mode="continue" with overlap >= 1)
pipe = DataPipeline(stream, tokenizer=tok, batch_size=4, seq_len=1024, shift_labels=False)

# Option 2 (convert an already-shifted batch; returns input_ids, attention_mask, position_ids, labels)
hf_inputs = batch.as_hf_inputs()
```

To sanity-check any batch at runtime, call `verify_causal_label_alignment(batch.input_ids, batch.labels)`. It reports `"shifted"`, `"unshifted"`, `"double_shifted"`, `"ambiguous"`, `"empty"`, or `"unknown"`.

### How do I make deterministic streaming train/val splits without `.memmap`?

Use `HashPinFilter`. It stores 128-bit document hashes at 16 bytes per document in a compact `LMPN` `.lmpn` manifest:

```python
from luminamoon.data import DataPipeline, HashPinFilter

val_pins = HashPinFilter(mode="record", max_docs=256, path="val_pins.lmpn")
for _ in DataPipeline(stream, tokenizer=None, batch_size=1, dedup=None, rank=0, world_size=1, filter_fn=val_pins):
    if val_pins.is_complete:
        break
val_pins.save()

train_pins = HashPinFilter(mode="record", exclude_path="val_pins.lmpn", path="train_pins.lmpn")
val_replay = HashPinFilter.load("val_pins.lmpn")  # check val_replay.missing_count after replay
```

Three tiny details that will save you a headache:

- Keep the **same `clean` and `mask_pii` settings** across record and replay runs, because `DataPipeline` runs `filter_fn` on text after cleaning and PII masking.
- Once `torch.distributed` is initialized (for example under `torchrun`), pass explicit `rank=0, world_size=1` when recording a global manifest on rank 0 so `DataPipeline` doesn't auto-shard the scan by `torch.distributed.get_world_size()`.
- Set **`drop_last=False`** when replaying a validation split. `HashPinFilter` commits hashes only for batches actually yielded, so `drop_last=True` will honestly count any dropped tail-batch document in `missing_count`.

### Can I reuse a `HashPinFilter` `.lmpn` file across Rust and pure-Python wheels?

Nope, and it won't let you fail silently either. The Rust extension hashes documents with **`xxh3_128`** (`algo_id=1`), while the pure-Python fallback wheel (`py3-none-any`) uses **`blake2b_128`** (`algo_id=2`). Every `LMPN` manifest records `algo_id` in its 16-byte header, checks file size integrity first, and raises a clear `ValueError` if you load it under a different backend (check `pin_filter.hash_algorithm`).

### What is the difference between the four packing modes?

Pick based on whether you care more about zero padding waste or keeping long documents intact:

| Mode | Document Handling | Padding Waste | Key Detail |
| :--- | :--- | :--- | :--- |
| **`"best_fit"`** *(default)* | Packs whole documents (up to `pack_window=64`) | Low | Preserves document boundaries via `doc_ids` |
| **`"concat"`** | Streams tokens continuously across documents | Minimal | Highest token utilization |
| **`"pad"`** | One document per sequence, padded to `seq_len` | Higher | Simplest per-document batching |
| **`"continue"`** | Splits long documents across consecutive batches along persistent lanes | Low | Supports `overlap`, `position_mode` (`"global"` / `"chunk_local"`), and `cont_token_id`; overlap targets are auto-masked to `-100` in `labels` (plus optional per-document `loss_mask` input for SFT) |

---

## `luminamoon.nn` (Ra-Family) and Hardware

### Can I drop just one `luminamoon.nn` layer into an existing PyTorch model?

Of course! You don't have to adopt the whole stack:

- **Core Ra-Family (PyTorch + lightweight `StandaloneModule` / NumPy fallback):** `RaNorm`, `RaBatchNorm2d`, `DynamicRaTanh`, `RaTanh`, `RaGELU`, `RaSwiGLU`, `RaGLU`, `RaAttention`, `RaMoE`, and `LinearCrossEntropy`.
- **Extended modules (PyTorch-only):** `QRoPE`, `LatentKVAttention`, `SlotCrossAttention`, `ReversibleDKDBlock`/`ReversibleDKDStack`, and `CausalMemoryTap`.

Swap in just `RaNorm` for `nn.RMSNorm`, or just chunked `LinearCrossEntropy` for full-vocab cross-entropy, with no all-or-nothing commitment required.

### Why avoid `exp()`, `tanh`, or `sqrt()`, and what's the catch?

Short version: GPUs fly through fused multiply-adds (`FMA`), while special math functions (`MUFU`: `exp`, `tanh`, `sqrt`) run much slower and can create sharp numerical extremes in 16-bit precision.

The `luminamoon.nn` modules (`RaNorm`, `ra_softmax`, `RaSwiGLU`, `RaTanh`) and Triangle Family optimizer modes (`"T2"` `tanh`-free; `"T1"` `tanh`-free and `sqrt`-free) rely on bounded algebraic ratios, compact support in `ra_softmax` ($\Delta < 1 / \mathrm{scale}$), and cancellation-free backward formulas.

And the honest catch:

- Because rational activations and attention have slightly different curvature and tail behavior than `exp`-based layers, you cannot swap pretrained `softmax`/`RMSNorm`/`SiLU` weights zero-shot without finetuning or training from scratch.
- Whether it ends up faster depends on your sequence length, vocabulary size, and whether Triton/cuBLAS kernels are active on your GPU; always profile on your own shapes.

### What works on Linux, Windows, macOS (`MPS`), AMD `ROCm`, and Colab T4?

Most setups work straight from a prebuilt wheel; building from source is only needed for optional Cargo features:

- **Linux CUDA (`sm_75+`):** Prebuilt `manylinux` wheels (Python `3.10` to `3.15+`, with Linux CI also testing free-threaded `3.14t`/`3.15t`) + Triton JIT (`pip install "luminamoon[gpu]"`). On **Colab / Kaggle T4 (`sm_75`)**, pair `torch.float16` (`master_weights="none"` or `"semi"`) or `torch.amp.autocast("cuda", dtype=torch.float16)` with `torch.amp.GradScaler("cuda")` so layer gradients do not underflow during `loss.backward()`.
- **Windows (`win_amd64`):** Prebuilt wheel runs out of the box on CPU (Rust SIMD) and CUDA (PyTorch `eager`) even without Visual Studio C++ Build Tools; install `triton-windows` + MSVC `cl.exe` when you want fused Triton GPU kernels.
- **macOS Apple Silicon (`macosx_11_0_arm64`):** Prebuilt wheel runs CPU tensors via Rust ARM64 `NEON`, and PyTorch `MPS` tensors via PyTorch `eager` on Metal (Triton JIT targets CUDA/XPU).
- **AMD `ROCm`:** PyTorch ROCm GPU tensors route through Triton JIT (when available) or PyTorch `eager`, while host-backed Rust Triton AOT includes 10 ROCm targets (`gfx908..gfx1250`).
- **Universal fallback wheel (`py3-none-any`):** Pure-Python fallback when no platform wheel matches your machine (PyTorch `eager` / NumPy and `blake2b_128` hashing).
- **Opt-in Cargo features (source build only):**

    - `--features cubecl` (`cubecl-wgpu`, `cubecl-cuda`, `cubecl-hip`, `cubecl-metal`, `cubecl-vulkan`, `cubecl-cpu`): Kept opt-in so the default wheel doesn't triple in size.
    - `--features experimental`: Enables experimental Rust kernels alongside `luminamoon.experimental.*` (which emits a one-time `LuminaExperimentalWarning`, silenceable via `warn=False`, `LUMINAMOON_SUPPRESS_EXPERIMENTAL_WARNINGS=1`, or `LUMINAMOON_SUPPRESS_WARNINGS=1`).

### Any known caveats in `2.1.1` I should know before jumping in?

Always better to hear the rough edges up front:

- **Experimental modules:** `luminamoon.experimental.*` remains opt-in research code and may change across minor releases without a deprecation window.
- **GPU test coverage:** Internal `2.0.x`/`2.1.x` GPU testing has run on NVIDIA **L4 (`sm_89`)** and **2x T4 (`sm_75`)** (alongside Linux, Windows, and macOS CPU CI). Large multi-node clusters and non-NVIDIA datacenter GPUs haven't been benchmarked at scale internally.
- **Python 3.10 deprecation notice:** Importing `luminamoon` on Python 3.10 emits a `DeprecationWarning`. Python 3.10 remains supported through `2.0.x` and `2.1.x` (with a 6-month security-only bridge on `2.1.x`) and is scheduled to be dropped in `2.2.0`.
- **Internal checks vs published papers:** Numbers listed in changelogs come from single-run or small-scale internal integration checks, not peer-reviewed multi-seed benchmarks.

---

Still scratching your head or hit something weird? Run `luminamoon doctor`, peek at the [User Guide](../../en/02_user_guide.md) and [Configuration & API Reference](../../en/03_configuration_api.md), or drop by [GitHub Issues](https://github.com/cloverx-id/luminamoon/issues) / [Discussions](https://github.com/cloverx-id/luminamoon/discussions)...
