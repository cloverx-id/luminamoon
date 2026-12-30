# Configuration & API Reference

Class and function signatures, parameter tables, public methods, and validation rules for **LuminaV (`luminamoon.optimizer`)**, **Lumina Moon Data Engine (`luminamoon.data`)**, **Neural Network Components (`luminamoon.nn`)**, and the **CLI (`luminamoon.cli`)**.

---

## API 2.0 Stability and Deprecation Policy

The **Lumina Moon 2.0** public API is stable across the `2.x.y` release line starting with `2.0.0`. Breaking changes to documented public signatures or return contracts are avoided across minor and patch updates; parameter default updates follow the rules in [Updates & Security Lifecycle](../updates_and_security/README.md#11-default-and-behavior-change-policy-within-2x).

### Deprecation Window (At Least `3` Minor Releases)

Whenever a documented public class, function, keyword argument, or option value needs to be retired or replaced during the stable `2.x` series:

1. **Explicit `DeprecationWarning`**: The deprecated interface emits a standard Python `DeprecationWarning` stating which version deprecated it, what replaces it, and the earliest target minor version for removal.
2. **Compatibility Window**: Deprecated public APIs remain functional for **at least 3 minor releases (`2.<minor>.x`)** before removal (for example, a symbol deprecated in `2.2.0` remains supported through `2.2.x`, `2.3.x`, and `2.4.x`, and is eligible for removal starting in `2.5.0`), giving users time to migrate.
3. **Documented Migration Notes**: Every deprecation and its replacement are recorded in [`changelogs/SOFTWARE_CHANGELOG.md`](../../changelogs/SOFTWARE_CHANGELOG.md) alongside a concrete before/after migration snippet.

### Stability Tiers

| Surface Tier | Scope | Compatibility Commitment (`2.0.0+` GA) |
| :--- | :--- | :--- |
| **Stable Public API (`2.0.0+`)** | Top-level exports in `luminamoon`, `luminamoon.optimizer` (`LuminaV`, `AutoTune`, `ModelProfile`, `InBackwardController`, `attach_in_backward`), `luminamoon.nn` (`L1BatchNorm2d`, `RaNorm`, `DynamicRaTanh`, `RaTanh`, `RaGELU`, `RaSwiGLU`, `RaGLU`, `ra_softmax`, `RaAttention`, `LinearCrossEntropy`, `RaMoE`, functional counterparts, and PyTorch position/latent-attention/reversible-block/memory modules such as `QRoPE`, `LatentKVAttention`, `SlotCrossAttention`, `ReversibleDKDBlock`, `ReversibleDKDStack`, `OrthogonalHub`, `DirectiveGate`, `TwoTierMemory`, `CausalMemoryTap`, `use_attention_backend`), `luminamoon.data` (`DataPipeline`, `TokenBatch`, `SequencePacker`, `HashPinFilter`, `verify_causal_label_alignment`, `FusedPipeline`, `LuneString`, `StateTracker`, `StreamCoordinate`, `ResumablePipeline`, `TokenRingBuffer`, filters, deduplicators), and `luminamoon.cli`. | Backward compatibility across `2.x.y`; any removal requires a `DeprecationWarning` kept active for **at least 3 minor releases (`2.<minor>.x`)**. |
| **Opt-in & Hardware-Gated Backends** | Feature-gated crates (`cubecl`), pre-compiled AOT GPU targets, and upstream runtime hooks (such as `torch._grouped_mm` on `sm_90+`). | Public selection flags (`execution="auto"`, etc.) remain stable; internal dispatch automatically falls back to standard kernels if an optional runtime or driver is unavailable. |
| **Experimental Modules (`luminamoon.experimental`)** | Opt-in research modules under `luminamoon.experimental` (`nn`, `optimizer`, `data`), such as `PrecisionWrapper`, `LuminaVL1Experimental`, `HadamardRaNorm`, and low-bit / compressed helpers. | Requires PyTorch when accessing `experimental.{nn, optimizer, data}`; emits `LuminaExperimentalWarning` on use (`warn=False`, `LUMINAMOON_SUPPRESS_EXPERIMENTAL_WARNINGS=1`, or `LUMINAMOON_SUPPRESS_WARNINGS=1` to silence) and may change or be removed across minor releases without a deprecation window. |
| **Private Internals (`_*`)** | Underscore-prefixed modules, helpers, and raw FFI bindings (`_luminamoon_*`, `_compat`, `_sources`, `_loader_ops`, `_ring_codec`, `_attention_ops`, `_attention_bias_ops`, `_attention_dispatch`, `_reversible_ops`, `_custom_ops*`, `_loss_ops`, `_cli_sections`). | Internal implementation details; may change between minor releases without deprecation warnings. |

---

## Part I: LuminaV Optimizer API

### 1. Constructor Signature (`LuminaV`)

```python
from luminamoon import LuminaV

optimizer = LuminaV(
    model.parameters(),
    lr=3.0e-4,
    betas=(0.9, 0.999),
    eps=1.0e-8,
    weight_decay=8.0e-2,
    cautious_weight_decay=False,
    variance_type="standard",
    variance_temper=3.0,
    momentum_type="standard",
    tau=0.8,
    lam=0.3,
    cautious=False,
    cautious_clamp_min=0.5,
    buffer=2,
    stochastic_rounding=True,
    bound=True,
    bound_type="coordinate",
    bound_ratio=0.05,
    bound_floor=1.0e-2,
    master_weights="none",
    execution="auto",
    fused_single_pass=True,
    fuse_tensors=False,
    bucket_cap_mb=500.0,
    prewarm_jit=True,
    ema_decay="auto",
    fsdp_sync=False,
    seed=1337,
    tuning=None,
)
```

### 2. Optimizer Parameter Reference Table

| Parameter | Type | Default | Allowed Values | Technical Description |
| :--- | :--- | :--- | :--- | :--- |
| `params` | `Iterable` | *(Required)* | Tensor list, NumPy array list, or parameter group dicts | Model parameter weights to optimize. |
| `lr` | `float` | `3.0e-4` | $\ge 0.0$ | Primary learning rate. |
| `betas` | `Tuple[float, float]` | `(0.9, 0.999)` | $0.0 \le \beta < 1.0$ | First-order ($\beta_1$) and second-order ($\beta_2$) momentum decay coefficients. |
| `eps` | `float` | `1.0e-8` | $> 0.0$ | Numerical stability constant preventing division by zero. |
| `weight_decay` | `float` | `8.0e-2` | $\ge 0.0$ | Decoupled weight decay coefficient (AdamW style). |
| `cautious_weight_decay` | `bool` | `False` | `True`, `False` | Applies weight decay only where `step_val * param >= 0.0` (CWD). |
| `variance_type` | `str` | `"standard"` | `"standard"`, `"rtv"` | 2-buffer variance update: standard L2 or Rational-Tempered Variance (RTV). |
| `variance_temper` | `float` | `3.0` | $> 0.0$ | RTV outlier-tempering ratio relative to $\max(\sigma _ {\text{prev}}, \lvert m _ {\text{prev}}\rvert)$. |
| `momentum_type` | `str` | `"standard"` | `"standard"`, `"rpm"` | Momentum update: standard EMA or opt-in pairwise Cayley rotation (RPM) on adjacent coordinates. |
| `tau` | `float` | `0.8` | $> 0.0$ | Temperature parameter for Dual-Buffer Convex Lookahead Momentum (CLM) scaling (default `0.8`; `2.0`–`3.0` is a useful opt-in range for high-LR LLM pretraining; note: raising `lr` alongside `tau` also scales effective decoupled weight decay `lr * weight_decay` unless `weight_decay` is scaled down proportionally). |
| `lam` | `float` | `0.3` | $\ge 0.0$ | $L_1$ gradient-momentum residual damping weight ($\lambda$, practical tuning range `0.1`–`0.3`) on $\lvert d_t \rvert = \lvert g_t - m _ {t-1} \rvert$ in 1-Buffer TD-CLM (`buffer=1`) and Buffer T (`buffer="T1"`, `"T2"`). |
| `cautious` | `bool` | `False` | `True`, `False` | Enables opt-in cautious masking (updates only applied when $u \cdot g > 0$; default changed from `True` to `False` in `v2.1.0`, enabling a reduction-free elementwise single-pass path with `bound_type="coordinate"`; pass `cautious=True` to keep `v2.0.x` behavior). |
| `cautious_clamp_min` | `float` | `0.5` | $0.0 < x \le 1.0$ | Floor clamp for cautious mask ratio to prevent over-amplification. |
| `buffer` | `int \| str` | `2` | `2`, `1`, `"T2"`, `"T1"` (`"t2"`, `"t1"`) | Momentum buffer mode: `2` (2-Buffer CLM), `1` (1-Buffer Triangle-Damped CLM / TD-CLM), `"T2"` (Buffer T2, 2-buffer `tanh`-free), or `"T1"` (Buffer T1, 1-buffer `tanh`-free, `sqrt`-free). |
| `stochastic_rounding` | `bool` | `True` | `True`, `False` | Enables MurmurHash3-style + 3D Weyl-Kronecker stochastic rounding for FP16/BF16 weights and states. |
| `bound` | `bool` | `True` | `True`, `False` | Enables gradient step bounding. |
| `bound_type` | `str` | `"coordinate"` | `"coordinate"`, `"radial"` | Bounding mode: `"coordinate"` (element-wise / per-element) or `"radial"` (per-tensor $L_2$ norm). |
| `bound_ratio` | `float` | `0.05` | $> 0.0$ | Maximum update step ratio relative to parameter scale (to disable bounding, set `bound=False`). |
| `bound_floor` | `float` | `1.0e-2` | $> 0.0$ | Coordinate bound floor radius $f$: $\rho\sqrt{p^2 + f^2}$ (`buffer=1,2`) or $\rho(\lvert p\rvert + f)$ (`"T1","T2"`). |
| `master_weights` | `str` | `"none"` | `"none"`, `"semi"`, `"full"` | Mixed-precision master weight strategy: `"none"` (low-precision states), `"semi"` (FP32 master weights with 16-bit states), or `"full"` (FP32 master weights and states). |
| `execution` | `str` | `"auto"` | `"auto"`, `"triton"`, `"cubecl"`, `"simd"`, `"eager"`, `"scalar"` | Target hardware backend route. Under `"auto"`, `LuminaV` benchmarks available backends on the first step (timing only the last few steps, cached per model shape and device) and routes to the fastest working backend. Explicit `"triton"` / `"cubecl"` fail fast with OS-specific install instructions when unavailable. |
| `fused_single_pass` | `bool` | `True` | `True`, `False` | Active only when `cautious=True` or `bound_type="radial"` (`needs_ema_sync=True`): fuses parameter updates with lagged EMA scalar tracking for `t > 1`. Default `cautious=False` + `bound_type="coordinate"` runs an elementwise single-pass update with zero EMA lag. |
| `fuse_tensors` | `bool` | `False` | `True`, `False` | Coalesces parameter groups into contiguous 1D buffers with views to improve DRAM/TLB memory locality on Vision models (CNN, ViT); on GPU, updates still dispatch per-slice via the multi-tensor kernel. Not recommended for large LLMs or FSDP sharding. |
| `bucket_cap_mb` | `float` | `500.0` | $> 0.0$ | Maximum memory capacity per contiguous chunk in MB when `fuse_tensors=True`. Emits a `UserWarning` if set to a non-default value (`!= 500.0`) or specified in a param group while `fuse_tensors=False`. |
| `prewarm_jit` | `bool` | `True` | `True`, `False` | Pre-compiles Triton launch kernels during initialization before the first training step. |
| `ema_decay` | `float \| str \| None` | `"auto"` | `"auto"`, `None`, or float $(0.0, 1.0)$ | EMA tracking coefficient for mask and bounding. `"auto"` or `None` sets `0.95` (`buffer=1`, `"T1"`) or `0.80` (`buffer=2`, `"T2"`). |
| `fsdp_sync` | `bool` | `False` | `True`, `False` | Synchronizes reduction statistics and global stochastic-rounding shard offsets across sharded parameter ranks (FSDP1, FSDP2/`DTensor`, HSDP). Leave `False` for replicated DDP models, where each rank already holds full parameters and stateless stochastic rounding stays identical across ranks without extra collectives. |
| `seed` | `int` | `1337` | $0 \le \text{seed} \le 4294967295$ | Base seed for deterministic MurmurHash3-style + 3D Weyl-Kronecker stochastic rounding. |
| `tuning` | `AutoTune \| dict \| None` | `None` | `AutoTune(model[, loss_fn=...])`, dict, `None` | Overrides any omitted tunable hyperparameter in `LuminaV.defaults` (all 25 keys in `_TUNABLE_DEFAULT_MAP`) without overriding explicit user arguments, and saves resolved settings under `state_dict()["luminav_tuning"]`. |

### 3. `LuminaV` Public Attributes & Methods

#### Attributes & Properties

| Attribute / Property | Type | Description |
| :--- | :--- | :--- |
| `MATH_VERSION` | `str` | Class attribute returning the active optimizer mathematical specification version (`"2.0.0"`). |
| `defaults` | `dict[str, Any]` | Default hyperparameter dictionary applied to parameter groups. |
| `param_groups` | `list[dict[str, Any]]` | Parameter groups managed by the optimizer (standard PyTorch optimizer layout). |
| `state` | `dict[Any, dict[str, Any]]` | Per-parameter state dictionary (`step`, `exp_avg`, optional `exp_avg_sq`, optional `master_param`, and `scratch`). |
| `last_backend` | `str \| None` | Name of the hardware backend that executed the most recent optimization step. |
| `resolved_execution` | `str \| None` | Concrete backend target chosen by `execution="auto"` after benchmarking. |
| `tuning` | `AutoTune \| dict \| None` | Original tuning object or override dict passed to the constructor. |
| `tuning_info` | `dict[str, Any] \| None` | Resolved tuning metadata (sources, model profile, and backend timings) persisted under `state_dict()["luminav_tuning"]`; `None` when `tuning=None` until `execution="auto"` resolves or `load_state_dict()` restores it. |
| `benchmark_results` | `dict[str, Any] \| None` | Steady-state backend timing results from `AutoTune` or `execution="auto"` resolution. |
| `fuse_tensors` | `bool` | Whether parameter-group 1D tensor coalescing is enabled. |
| `bucket_cap_mb` | `float` | Maximum capacity per coalesced buffer bucket in MB when `fuse_tensors=True`. |
| `prewarm_jit` | `bool` | Whether Triton kernel pre-compilation ran at initialization. |
| `seed` | `int` | Base deterministic seed used by MurmurHash3-style + 3D Weyl-Kronecker stochastic rounding. |

#### Public Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `step` | `step(closure=None, grads=None) -> float \| None` | Executes one optimization step. Pass `grads` explicitly when optimizing standalone NumPy arrays. |
| `zero_grad` | `zero_grad(set_to_none=True) -> None` | Resets gradients of all managed parameters. |
| `add_param_group` | `add_param_group(param_group: dict[str, Any]) -> None` | Validates and registers an additional parameter group. |
| `attach_in_backward` | `attach_in_backward(*, clear_grad=True, enabled=True, pre_resolve_execution=True, warn=True) -> InBackwardController` | Registers PyTorch >= 2.1 post-accumulate-grad hooks so each leaf parameter updates during `loss.backward()`. |
| `state_dict` | `state_dict() -> dict[str, Any]` | Returns a `weights_only=True`-safe dict with `state`, `param_groups`, and `luminav_tuning`, stripping transient hardware buffers. |
| `load_state_dict` | `load_state_dict(state_dict: dict[str, Any]) -> None` | Restores optimizer state and `tuning_info`, resetting host-local `execution="auto"` resolution for cross-hardware portability. |
| `detect_hardware` | `LuminaV.detect_hardware() -> dict[str, Any]` | Static method returning host CPU SIMD, CubeCL, and Triton AOT capability metadata. |
| `probe_backends` | `LuminaV.probe_backends(*, force=False) -> dict[str, dict[str, Any]]` | Class method running cached live micro-probes across all optimizer and data backends. |
| `benchmark_backends` | `LuminaV.benchmark_backends(params, *, steps=7, measure_last=2, max_memory_mb=128.0, use_cache=False, **optimizer_kwargs) -> dict[str, Any]` | Class method benchmarking candidate backends and returning `winner`, `timings_ms`, `per_step_ms`, and `strategy`. |
| `get_math_version` | `LuminaV.get_math_version() -> str` | Class method returning `LuminaV.MATH_VERSION` (`"2.0.0"`). |
| `help` | `LuminaV.help(topic="optimizer", *, output=None, print_out=True, include_hardware=True) -> str` | Class method printing and optionally saving the optimizer reference. |

### 4. `AutoTune` & `ModelProfile`

`AutoTune` (`from luminamoon.optimizer import AutoTune`) is a two-mode hyperparameter and runtime tuner:

- **Mode 1 (`AutoTune(model)`)**: Profiles model geometry, precision (`fp32`/`bf16`/`fp16`), and free VRAM to select starting hyperparameters (`[prior]`), then benchmarks candidate backends over `steps` iterations while timing only the last `measure_last` steps.
- **Mode 2 (`AutoTune(model, loss_fn=...)`)**: Adds a full-model empirical hyperparameter and gradient-spike probe (`[empirical]`) supporting multi-parameter `search_space`, batch replay (`data`/`reset_data_fn`), optional `eval_fn`, warmup/LR schedules, and `pruning="halving"`, restoring parameters, module buffers (`BatchNorm` running stats), gradients, training mode, and RNG states unchanged before returning.

#### `AutoTune` Constructor Parameters

| Parameter | Type | Default | Allowed Values | Technical Description |
| :--- | :--- | :--- | :--- | :--- |
| `model_or_params` | `Any` | *(Required)* | `nn.Module`, Tensor/ndarray iterable, or param groups | Model or parameters to profile and benchmark. |
| `loss_fn` | `Callable \| None` | `None` | `None` or callable returning scalar loss | Optional Mode 2 loss callable enabling empirical LR and gradient-spike probing. |
| `optimizer_cls` | `Any \| None` | `None` | `None` (`LuminaV`) or PyTorch optimizer class | Target optimizer class (e.g., `torch.optim.AdamW`, `torch.optim.SGD`). |
| `tune_params` | `Iterable[str] \| None` | `None` | `None` (all) or subset of tunable keys | Restricts `tune.config` to the named hyperparameters. |
| `memory_priority` | `MemoryPriority` | `"balanced"` | `"balanced"`, `"low_memory"`, `"speed"`, `"high_precision"` | Prior preference balancing VRAM footprint (`buffer`, `master_weights`) against precision and throughput. |
| `tune_hardware` | `bool \| None` | `None` | `None`, `True`, `False` | Runs the steady-state backend benchmark (`None` enables it for `LuminaV` and skips it for external optimizers). |
| `steps` | `int` | `7` | $\ge 3$ | Total iterations executed per candidate backend during benchmarking. |
| `measure_last` | `int` | `2` | $1 \le x < \text{steps}$ | Number of trailing steady-state steps timed after warmup. |
| `lr_steps` | `int` | `5` | $\ge 2$ | Number of steps per candidate trial during Mode 2 empirical probing. |
| `lr_multipliers` | `tuple[float, ...]` | `(0.25, 0.5, 1.0, 2.0, 4.0)` | Positive floats | Multipliers applied around the prior learning rate during Mode 2 empirical probing. |
| `safety_factor` | `float` | `0.65` | $(0.1, 1.0]$ | Conservative scaling factor applied to the winning Mode 2 learning rate. |
| `data` | `Iterable[Any] \| None` | `None` | `None` or batch iterable | Optional batch iterable replayed identically across Mode 2 trials (caches one-shot iterators and stateful pipelines). |
| `reset_data_fn` | `Callable[[], Any] \| None` | `None` | `None` or zero-arg callable | Optional callback invoked before each trial to reset external data loader state. |
| `eval_fn` | `Callable[..., Any] \| None` | `None` | `None` or callable returning scalar | Optional validation loss callable evaluated under `torch.no_grad()` to score Mode 2 trials. |
| `lr_warmup_steps` | `int \| float` | `0` | $0 \le x < \text{lr steps}$ or $(0, 1)$ | Linear LR warmup steps (integer count or fractional ratio of `lr_steps`). |
| `lr_schedule` | `ScheduleSpec` | `"constant"` | `"constant"`, `"cosine"`, `"linear"`, or callable | Built-in LR schedule or callable `(step_idx, total_steps, peak_lr) -> float` for Mode 2 trials. |
| `lr_scheduler_fn` | `Callable[..., Any] \| None` | `None` | `None` or factory callable | Optional PyTorch LR scheduler factory `(optimizer, total_steps)` or `(optimizer,)`. |
| `search_space` | `Mapping[str, Sequence[Any]] \| None` | `None` | `None` or non-empty mapping | Candidate parameter grid for multi-parameter Mode 2 search (e.g., `lr`, `weight_decay`, `buffer`). |
| `search_strategy` | `SearchStrategy` | `"grid"` | `"grid"`, `"random"`, `"coarse_to_fine"` | Candidate exploration strategy over `search_space` or `lr_multipliers`. |
| `max_trials` | `int \| None` | `None` | `None` or $\ge 1$ | Optional trial budget cap (`"random"` defaults to `min(12, total)` when `None`). |
| `pruning` | `PruningMode` | `"none"` | `"none"`, `"halving"` | Trial pruning mode (`"halving"` runs successive halving when `lr_steps >= 8` and candidates `> 2`). |
| `max_rel_displacement` | `float \| None` | `None` | `None` or finite $> 0.0$ | Optional upper bound on relative parameter displacement per Mode 2 trial. |
| `param_groups_fn` | `Callable[..., Any] \| None` | `None` | `None` or callable `(model) -> param_groups` | Optional builder for custom per-layer `param_groups` (also applied by `tune.build()` on `nn.Module` inputs). |
| `search_seed` | `int` | `0` | Any `int` | Deterministic RNG seed for `"random"` candidate shuffling. |
| `strategy` | `TuneStrategy` | `"auto"` | `"auto"`, `"full"`, `"budgeted"` | Parameter sampling strategy for hardware benchmarking (`"auto"` chooses `"full"` when estimated state fits within 60% of free CUDA VRAM, or $\le 128$ MiB if CUDA VRAM cannot be queried, or $\le 256$ MiB on CPU; otherwise `"budgeted"`). |
| `max_memory_mb` | `float` | `128.0` | $> 0.0$ | Memory cap in MB applied to cloned sample buffers when running in `"budgeted"` mode. |
| `tune_fuse_tensors` | `bool` | `True` | `True`, `False` | Also benchmarks `fuse_tensors=True` vs `False` when evaluating backends. |
| `use_cache` | `bool` | `True` | `True`, `False` | Reuses cached backend timings for matching model shape, dtype, and device. |
| `candidates` | `list[str] \| None` | `None` | `None` or list of backend names | Optional explicit subset of backends to benchmark. |
| `verbose` | `bool` | `True` | `True`, `False` | Prints the formatted `summary()` table upon completion. |
| `**optimizer_kwargs` | `Any` | `{}` | Valid target optimizer kwargs | User-pinned overrides (`[user]`) preserved unchanged by `AutoTune`. |

#### `AutoTune` Public Attributes & Methods

| Member | Type / Signature | Description |
| :--- | :--- | :--- |
| `config` | `dict[str, Any]` | Active tuned configuration (filtered by `tune_params` if provided). |
| `full_config` | `dict[str, Any]` | Complete resolved configuration before `tune_params` filtering. |
| `sources` | `dict[str, str]` | Per-key source labels (`"prior"`, `"empirical"`, `"measured"`, `"measured-><backend>"`, `"runtime"`, `"default"`, `"user"`). |
| `profile` | `ModelProfile` | Detected architecture, parameter count, dtype, and VRAM profile. |
| `notes` | `list[str]` | Diagnostic notes from priors, spike detection, or low-VRAM skips. |
| `lr_probe_results` | `dict[str, Any] \| None` | Empirical probe output when `loss_fn` is supplied (`None` in Mode 1). |
| `results` / `benchmark_results` | `dict[str, Any] \| None` | Full backend benchmark dictionary (`None` when `tune_hardware=False`). |
| `execution` | `ExecutionMode \| None` | Winning backend measured during benchmarking. |
| `fuse_tensors` | `bool` | Recommended or user-overridden `fuse_tensors` flag. |
| `strategy` | `str` | Effective benchmark strategy (`"full"`, `"budgeted"`, or `"skipped"`). |
| `winner_label` | `str` | Label of the fastest benchmarked candidate (`"none"` if skipped). |
| `timings_ms` | `dict[str, float]` | Median trailing step latency in milliseconds per candidate. |
| `per_step_ms` | `dict[str, list[float]]` | Per-step latency traces in milliseconds per candidate. |
| `errors` | `dict[str, str]` | Failure messages for any unavailable or skipped candidate backend. |
| `steps` / `measure_last` | `int` | Executed total benchmark steps and measured trailing step count. |
| `sampled_params` / `sampled_bytes` | `int` | Number of parameter tensors and total bytes included in the benchmark. |
| `optimizer_name` | `str` | Resolved target optimizer class name. |
| `for_optimizer(optimizer_cls, **overrides)` | `dict[str, Any]` | Filters `config` to kwargs accepted by `optimizer_cls` (e.g., `AdamW`, `SGD`) with optional overrides. |
| `build(optimizer_cls, params, **overrides)` | `Any` | Instantiates `LuminaV(params, tuning=self, **overrides)` or `optimizer_cls(params, **for_optimizer(...))`; applies `param_groups_fn(params)` automatically when `params` is a `torch.nn.Module`. |
| `with_overrides(**overrides)` | `dict[str, Any]` | Returns a shallow copy of `config` merged with explicit overrides. |
| `to_metadata()` | `dict[str, Any]` | Serializes profile, `tuned_config`, sources, probe results, and timings into JSON/`weights_only`-safe primitives. |
| `summary()` | `str` | Formats a human-readable summary separating measured results and priors. |
| `AutoTune.clear_cache()` | `None` | Static method clearing the in-process backend benchmark cache. |

#### `ModelProfile` Dataclass Fields (`tune.profile`)

| Field | Type | Description |
| :--- | :--- | :--- |
| `architecture` | `str` | Inferred model family label (e.g., `"transformer"`, `"cnn"`, `"mlp"`, `"generic"`). |
| `total_params` | `int` | Total number of trainable scalar elements. |
| `param_tensors` | `int` | Number of trainable parameter tensors. |
| `param_bytes` | `int` | Total byte footprint of trainable parameters. |
| `median_width` | `int` | Median layer feature dimension across 2D+ weights. |
| `max_width` | `int` | Maximum layer feature dimension across 2D+ weights. |
| `depth` | `int` | Estimated block/layer depth of the model. |
| `dominant_dtype` | `str` | Most common parameter dtype (`"float32"`, `"bfloat16"`, `"float16"`, etc.). |
| `has_low_precision` | `bool` | `True` when any trainable parameter uses FP16 or BF16. |
| `has_fp16` / `has_bf16` | `bool` | Separate flags indicating presence of FP16 or BF16 parameters. |
| `has_batchnorm` / `has_moe` / `has_dtensor` | `bool` | Flags indicating detected BatchNorm layers, MoE layers, or FSDP2 `DTensor` parameters. |
| `device_type` | `str` | Primary parameter device type (`"cuda"`, `"cpu"`, `"mps"`, etc.). |
| `free_vram_bytes` / `total_vram_bytes` | `int \| None` | Free and total GPU memory in bytes when running on CUDA (`None` otherwise). |

`ModelProfile` also provides `to_dict() -> dict[str, Any]`.

### 5. `InBackwardController` & `attach_in_backward`

`opt.attach_in_backward(...)` and `luminamoon.optimizer.attach_in_backward(opt, ...)` return an `InBackwardController` that steps each trainable leaf parameter immediately as its gradient finishes during `loss.backward()` (PyTorch >= 2.1).

#### Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `optimizer` | `LuminaV` | *(Required on standalone call)* | Target PyTorch-mode `LuminaV` instance (`opt.attach_in_backward(...)` passes `self`). |
| `clear_grad` | `bool` | `True` | Sets `param.grad = None` immediately after each parameter updates to lower peak gradient VRAM. |
| `enabled` | `bool` | `True` | Initial active state of the backward hooks. |
| `pre_resolve_execution` | `bool` | `True` | Resolves `execution="auto"` synchronously at attach time before asynchronous backward hooks execute. |
| `warn` | `bool` | `True` | Emits one-time warnings for `clip_grad_norm_` incompatibility, multi-rank plain DDP, and double-stepping (`clear_grad=False`). |

#### Properties & Methods

| Member | Type / Signature | Description |
| :--- | :--- | :--- |
| `attached` | `bool` (read-only) | `True` while backward hooks are registered on optimizer parameters. |
| `enabled` | `bool` (read/write) | Enables or pauses per-parameter updates without detaching hooks. |
| `clear_grad` | `bool` (read/write) | Controls whether `param.grad` is cleared after each in-backward step. |
| `warn` | `bool` (read/write) | Controls runtime advisory warnings on this controller. |
| `num_hooks` | `int` (read-only) | Number of registered `post_accumulate_grad` hooks. |
| `stepped_in_pass` | `int` (read-only) | Count of parameters stepped during the current backward pass. |
| `total_param_steps` | `int` (read-only) | Cumulative parameter updates executed across all passes. |
| `attach()` / `detach()` / `refresh()` | `-> InBackwardController \| None` | Registers, removes, or re-registers hooks (call `refresh()` after `add_param_group` or toggling `requires_grad`). |
| `finish_step()` | `-> int` | Marks the backward pass complete, resets `stepped_in_pass`, advances `optimizer._step_count`, and returns stepped parameter count. |
| `accumulate()` | `ContextManager[None]` | Temporarily sets `enabled=False` for gradient-accumulation micro-batches before the final updating backward pass. |
| `reset_pass()` | `-> int` | Discards `stepped_in_pass` after an aborted backward pass and returns the discarded count. |
| `warn_if_double_step(param_groups)` | `-> None` | Checks whether `LuminaV.step()` was called while `clear_grad=False` already stepped gradients in backward. |

`InBackwardController` also supports the context-manager protocol (`with opt.attach_in_backward() as ctrl:`), automatically finalizing or resetting the pass and detaching hooks on exit.

### 6. Parameter Validation & Typo Suggestions

If an unrecognized string option is passed, `LuminaV` computes the Levenshtein distance and raises a `ValueError` with a suggestion:

```python
LuminaV(model.parameters(), bound_type="radal")
# ValueError: Invalid bound_type: 'radal'. Expected one of 'coordinate', 'radial'. Did you mean 'radial'?
```

---

## Part II: Lumina Moon Data Engine API (`luminamoon.data`)

### 1. `DataPipeline`, `TokenBatch`, `SequencePacker`, & `HashPinFilter`

`DataPipeline` is the streaming pipeline. It handles multi-source mixing, distributed sharding, text cleaning, heuristic quality filtering, exact/near deduplication, PII masking, 128-bit hash-pinned splits (`HashPinFilter`), document-isolated packing, and resumable checkpointing:

```python
from luminamoon.data import DataPipeline, HashPinFilter, SequencePacker, TokenBatch

pin_filter = HashPinFilter(mode="record", max_docs=1000)

pipe = DataPipeline(
    source=raw_dataset,
    tokenizer=my_tokenizer,
    batch_size=4,
    seq_len=2048,
    packing="best_fit",           # "best_fit" | "concat" | "pad" | "continue"
    pack_window=64,
    quality="pretraining",        # None | "pretraining" | "fineweb" | QualityFilter
    dedup="exact",                # None | "exact" | "minhash" | "hybrid" | deduplicator
    mask_pii=False,
    filter_fn=pin_filter,
    checkpoint="./cache/train",
    overlap=0,                    # mode="continue": overlap tokens across consecutive chunks
    position_mode="global",       # "global" | "chunk_local"
    cont_token_id=None,           # optional continuation prefix token for mode="continue"
    carry_boundary_label=None,    # None defaults to True for "continue" when shift_labels=True
    shift_labels=True,            # True: +1 shifted for LinearCrossEntropy; False: unshifted for HF
)
for batch in pipe:
    # Prefer passing batch.doc_ids directly to RaAttention / ra_attention on CUDA
    # for Triton SRAM block-sparse document isolation; use batch.causal_doc_mask()
    # when targeting dense attention layers.
    attn_mask = batch.causal_doc_mask()
    pipe.commit()
```

#### `DataPipeline` Constructor Parameters

| Parameter | Type | Default | Allowed Values / Notes | Technical Description |
| :--- | :--- | :--- | :--- | :--- |
| `source` | `Iterable \| Mapping[str, Any]` | *(Required)* | Single iterable or `{"name": iterable \| (iterable, weight)}` | Input record stream or weighted multi-source mixture (`weight > 0`). |
| `tokenizer` | `Any \| None` | `None` | Callable / HF tokenizer or `None` | Tokenizer encoding cleaned text into token IDs (`None` yields raw text / `LuneString` batches). |
| `batch_size` | `int` | `4` | $> 0$ | Number of packed sequences (or text items) per yielded batch. |
| `seq_len` | `int` | `2048` | $> 0$ | Target token sequence length per row when `tokenizer` is provided. |
| `packing` | `str` | `"best_fit"` | `"best_fit"`, `"concat"`, `"pad"`, `"continue"` | Sequence packing strategy (maps to `SequencePacker.mode`). |
| `pack_window` | `int` | `64` | $\ge 1$ (clamped to at least `batch_size`) | Candidate document buffer window size for `"best_fit"` bin packing. |
| `eos_token_id` | `int \| None` | `None` | Token ID or `None` | End-of-sequence token appended between documents (`None` inherits `tokenizer.eos_token_id`). |
| `pad_token_id` | `int \| None` | `None` | Token ID or `None` | Padding token ID (`None` inherits `tokenizer.pad_token_id`, else `0`). |
| `ignore_index` | `int` | `-100` | Any `int` | Target label ID ignored by cross-entropy loss on padding and masked boundaries. |
| `drop_last` | `bool` | `False` | `True`, `False` | Drops trailing incomplete batches when the stream ends. |
| `text_key` | `str` | `"text"` | Field name string | Mapping key extracted when stream items are dictionaries. |
| `clean` | `bool \| TextCleaner` | `True` | `True`, `False`, `TextCleaner` | Enables Rust SIMD text cleaning (`True` creates default `TextCleaner()`). |
| `quality` | `str \| QualityFilter \| None` | `None` | `None`, `"pretraining"`, `"fineweb"`, `QualityFilter` | Heuristic document quality filter preset or custom instance. |
| `dedup` | `str \| StreamDeduplicator \| MinHashDeduplicator \| None` | `None` | `None`, `"exact"`, `"minhash"`, `"hybrid"`, or instance | Exact XXH3-128, MinHash LSH, or combined streaming deduplication. |
| `mask_pii` | `bool \| PIIMasker` | `False` | `True`, `False`, `PIIMasker` | Masks emails, IPs, API keys, and payment cards (`True` uses default `PIIMasker()`). |
| `filter_fn` | `Callable[[str], bool] \| None` | `None` | Predicate or `HashPinFilter` | Custom post-curation filter; `HashPinFilter` automatically uses deferred commit matching emitted batches. |
| `rank` | `int \| None` | `None` | `0` to `world_size - 1`, or `None` | Distributed shard rank (`None` auto-detects `torch.distributed` and DataLoader worker ID). |
| `world_size` | `int \| None` | `None` | $> 0$ or `None` | Total distributed shard count (`None` auto-detects `torch.distributed` and DataLoader worker count). |
| `seed` | `int \| None` | `None` | Integer seed or `None` | Deterministic seed for multi-source mixing and streaming shuffle buffer. |
| `shuffle_buffer` | `int` | `0` | $\ge 0$ | Streaming reservoir shuffle buffer size (`0` disables shuffling). |
| `checkpoint` | `str \| Path \| None` | `None` | Base path stem or `None` | Base path for `.state.json` and `.dedup` WAL files (writes per-rank files `<checkpoint>/rank_<rank>.state.json` and `.dedup` when `world_size > 1`). |
| `device` | `Any \| None` | `None` | PyTorch device or `None` | Optional target device for yielded `TokenBatch` tensors. |
| `non_blocking` | `bool` | `True` | `True`, `False` | Uses asynchronous host-to-device tensor copies when `device` is set. |
| `return_lune_string` | `bool` | `False` | `True`, `False` | Returns a `LuneString` instead of `list[str]` when running without a tokenizer (`return_string_tensor` is kept as a deprecated alias until `2.5.0`). |
| `prefetch_batches` | `int` | `0` | $\ge 0$ | Number of background worker batches to prefetch (`0` runs synchronously). |
| `overlap` | `int` | `0` | `0` if `packing != "continue"`; else `0` to `seq_len - 1` (`seq_len - 2` if `cont_token_id` is set) | Token overlap carried across consecutive chunks in `packing="continue"`. |
| `position_mode` | `str` | `"global"` | `"global"`, `"chunk_local"` | Position ID numbering across continuation chunks (`"global"` keeps monotonic offsets; `"chunk_local"` resets per chunk). |
| `cont_token_id` | `int \| None` | `None` | Token ID or `None` | Optional continuation prefix token inserted at the start of continuation chunks in `packing="continue"`. |
| `carry_boundary_label` | `bool \| None` | `None` | `None`, `True`, `False` | Carries the first token of the next chunk as the boundary label of the previous chunk (`None` enables it when `packing="continue"` and `shift_labels=True`; `True` requires `shift_labels=True`). |
| `shift_labels` | `bool` | `True` | `True`, `False` | `True` emits `+1`-shifted labels for `LinearCrossEntropy`; `False` emits unshifted labels aligned with `input_ids` for Hugging Face `AutoModelForCausalLM`. |

#### `DataPipeline` Public Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `commit` | `commit() -> None` | Persists consumed source cursors and token counts to `.state.json` and flushes $O(\Delta)$ `.dedup` WAL entries. |
| `state_dict` | `state_dict() -> dict[str, Any]` | Exports PyTorch `Stateful` / DCP-compatible pipeline checkpoint state. |
| `load_state_dict` | `load_state_dict(state: dict[str, Any]) -> None` | Restores source cursors, epoch, packer state, and deduplication offsets from a checkpoint dict. |
| `reset` | `reset() -> None` | Resets stream cursors and packer buffers back to the start of the current epoch. |
| `set_epoch` | `set_epoch(epoch: int) -> None` | Updates the epoch counter (re-seeding deterministic mixing/shuffling) and resets stream cursors. |
| `as_collate_fn` | `as_collate_fn() -> Callable[[list[Any]], Any]` | Exports the pipeline's cleaning, quality, dedup, PII, and `filter_fn` stages as a PyTorch `DataLoader` `collate_fn`. |
| `close` | `close() -> None` | Stops any active background prefetch thread and releases resources. |

#### `TokenBatch` Dataclass Fields & Methods

| Field / Method | Type / Signature | Default | Description |
| :--- | :--- | :--- | :--- |
| `input_ids` | `Tensor \| ndarray` | *(Required)* | `(B, T)` `int64` input token IDs. |
| `labels` | `Tensor \| ndarray` | *(Required)* | `(B, T)` `int64` causal targets (`ignore_index` on padding, masked tokens, and document boundaries). |
| `doc_ids` | `Tensor \| ndarray` | *(Required)* | `(B, T)` `int32` per-row document IDs (`0` = padding, `1..K` = distinct packed documents). |
| `position_ids` | `Tensor \| ndarray` | *(Required)* | `(B, T)` `int64` per-document position indices. |
| `cu_seqlens` | `list[list[int]]` | *(Required)* | Per-row cumulative document segment lengths (`[0, l1, l1 + l2, ...]`). |
| `attention_mask` | `Tensor \| ndarray` | *(Required)* | `(B, T)` `bool` mask (`True` for real tokens, `False` for padding). |
| `source_refs` | `list[tuple[str, int]]` | `[]` | `(source_name, source_row_idx)` pairs represented in this batch. |
| `is_continuation` | `Tensor \| ndarray \| None` | `None` | Optional `(B,)` `bool` mask flagging lane-locked continuation rows in `mode="continue"`. |
| `labels_shifted` | `bool` | `True` | `True` if `labels` are pre-shifted by `+1` token; `False` if aligned with `input_ids`. |
| `ignore_index` | `int` | `-100` | Sentinel label value excluded from cross-entropy loss. |
| `as_xy()` | `-> tuple[Any, Any]` | | Returns `(input_ids, labels)`. |
| `as_hf_inputs()` | `-> dict[str, Any]` | | Returns `{"input_ids", "attention_mask", "labels", "position_ids"}` with unshifted `labels` safe for Hugging Face `AutoModelForCausalLM` (no double-shifting). |
| `to(device, *, non_blocking=True)` | `-> TokenBatch` | | Moves all PyTorch tensors in the batch to `device`. |
| `causal_doc_mask(*, as_bool=True, dtype=None)` | `-> Tensor \| ndarray` | | Builds `(B, 1, T, T)` block-diagonal causal mask (`bool` when `as_bool=True`, additive `0.0 / -inf` when `as_bool=False`). |

Standalone alignment helper: `verify_causal_label_alignment(input_ids, labels, *, ignore_index=-100, min_match_ratio=0.95) -> str` returns `"shifted"` (`+1`), `"unshifted"` (`+0`), `"double_shifted"` (`+2`), `"empty"`, `"ambiguous"`, or `"unknown"`.

#### `SequencePacker` Constructor Parameters & Methods

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `batch_size` | `int` | `4` | Number of packed rows per emitted `TokenBatch`. |
| `seq_len` | `int` | `2048` | Sequence length `T` of each packed row. |
| `mode` | `str` | `"best_fit"` | Packing mode: `"best_fit"`, `"concat"`, `"pad"`, or `"continue"` (`SequencePacker.VALID_MODES`). |
| `pack_window` | `int` | `64` | Lookahead document window for `"best_fit"` bin packing. |
| `pad_token_id` | `int` | `0` | Token ID used to pad unused tail positions. |
| `ignore_index` | `int` | `-100` | Label value filled at padded and masked boundary positions. |
| `drop_last` | `bool` | `False` | Drops incomplete final batches on `flush()`. |
| `device` | `Any \| None` | `None` | Optional PyTorch target device for materialized batches. |
| `non_blocking` | `bool` | `True` | Asynchronous device transfer flag when `device` is set. |
| `overlap` | `int` | `0` | Token overlap between consecutive chunks in `mode="continue"`. |
| `position_mode` | `str` | `"global"` | Position ID mode: `"global"` or `"chunk_local"` (`SequencePacker.VALID_POSITION_MODES`). |
| `cont_token_id` | `int \| None` | `None` | Optional continuation prefix token ID for `mode="continue"`. |
| `carry_boundary_label` | `bool \| None` | `None` | Carries next-chunk first token onto previous chunk's final label (`None` -> `True` when `mode="continue"` and `shift_labels=True`). |
| `shift_labels` | `bool` | `True` | Emits `+1`-shifted labels (`True`) or unshifted labels (`False`). |

Key `SequencePacker` methods: `add_document(tokens, source_name="default", row_idx=0, *, pos_offset=0, loss_mask=None)`, `pop_ready_batches()`, `pop_ready_batches_with_meta()`, `flush()`, `flush_with_meta()`, `snapshot_state()`, `load_state(state)`, `iter_ready_batches_with_state()`, and `iter_flush_batches_with_state()`.

#### `HashPinFilter` (128-Bit Deterministic Hash-Pinned Splits)

`HashPinFilter` records and replays exact 128-bit document sets (`LMPN` 16-byte header + 16 bytes per hash using `xxh3_128` via Rust or `blake2b_128` in pure-Python fallback) for zero-overlap train/validation streaming splits without storing tokenized memmaps on disk:

```python
from luminamoon.data import DataPipeline, HashPinFilter

# Pass 1: record 512 validation documents and save a compact binary pin file
val_pin = HashPinFilter(mode="record", max_docs=512)
for _ in DataPipeline(val_stream, tokenizer=tok, filter_fn=val_pin, drop_last=False):
    pass
val_pin.save("val_split.lmpin")

# Pass 2: replay exact validation set and exclude it from training
replay_val = HashPinFilter.load("val_split.lmpin")
train_filter = HashPinFilter(mode="record", exclude_path="val_split.lmpin")
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `mode` | `Literal["record", "replay"]` | `"record"` | `"record"` captures accepted document hashes; `"replay"` accepts only hashes present in `pinned_hashes`. |
| `max_docs` | `int \| None` | `None` | Maximum accepted documents in `"record"` mode (`None` = unbounded; invalid in `"replay"` mode). |
| `pinned_hashes` | `Iterable[int] \| None` | `None` | Initial unsigned 128-bit hashes (required for `"replay"`, optional seed for `"record"`). |
| `exclude_hashes` | `Iterable[int] \| HashPinFilter \| None` | `None` | Hashes or another `HashPinFilter` whose documents are always rejected (disjoint splits). |
| `exclude_path` | `str \| Path \| None` | `None` | Path to a saved `.lmpin` manifest whose hashes are excluded. |
| `deduplicate` | `bool` | `True` | Rejects duplicate occurrences of the same 128-bit document hash within a pass. |
| `path` | `str \| Path \| None` | `None` | Optional default file path used by `save()` when called without arguments. |

| Property / Method | Type / Signature | Description |
| :--- | :--- | :--- |
| `hash_algorithm` | `str` (read-only) | Active 128-bit backend hash name (`"xxh3_128"` or `"blake2b_128"`). |
| `mode` | `Literal["record", "replay"]` | Active filter mode. |
| `hashes` | `tuple[int, ...]` | Recorded or target 128-bit hashes in deterministic order. |
| `expected_count` | `int` | Target hash count (`"replay"`) or recorded count (`"record"`). |
| `matched_count` | `int` | Number of documents accepted so far. |
| `missing_count` | `int` | Distinct pinned hashes not yet seen in `"replay"` mode (`0` in `"record"` mode). |
| `is_complete` | `bool` | `True` when all target hashes have been matched (`"replay"`) or `max_docs` reached (`"record"`). |
| `HashPinFilter.load(path, *, exclude_hashes=None, exclude_path=None, deduplicate=True)` | `-> HashPinFilter` | Class method loading a saved `.lmpin` manifest in `"replay"` mode (validates file size and active hash algorithm). |
| `HashPinFilter.compute_hash(text)` | `-> int` | Static method computing the active 128-bit unsigned integer hash of `str \| bytes`. |
| `save(path=None)` | `-> Path` | Atomically writes the binary `LMPN` manifest to `path` (or `self._path`). |
| `reset_replay()` | `-> None` | Clears matched-document counters before starting a fresh replay pass. |

`HashPinFilter` also supports direct callable evaluation (`pin_filter(text) -> bool`), `len(pin_filter)`, iteration over `hashes`, and membership checks (`text in pin_filter` or `hash_int in pin_filter`).

---

### 2. `FusedPipeline`

Fused multi-stage text normalization, heuristic filtering, and exact deduplication executed in parallel via Rayon and SIMD kernels (use `PIIMasker`, `DataPipeline`, or `ResumablePipeline` for PII masking):

```python
from luminamoon.data import FusedPipeline, LuneString

# Standard Instantiation:
pipeline = FusedPipeline(
    trim_whitespace=True,
    normalize_newlines=True,
    filter_quality=True,
    min_chars=10,
    min_entropy=2.0,
    max_repetition_ratio=0.3,
    max_symbol_ratio=0.2,
)

# Process batch -> returns dual-layout LuneString
tensor: LuneString = pipeline(["Sample text line 1", "Sample text line 2"])
```

| Parameter | Type | Default | Technical Description |
| :--- | :--- | :--- | :--- |
| `trim_whitespace` | `bool` | `True` | Strips leading and trailing Unicode whitespace using SIMD byte scanning. |
| `normalize_newlines` | `bool` | `True` | Normalizes CRLF (`\r\n`) and lone CR (`\r`) sequences into standard `\n`. |
| `filter_quality` | `bool \| None` | `None` | Enables heuristic quality filtering (`None` auto-enables when any quality threshold such as `min_chars` or `min_entropy` is set). |
| `min_chars` | `int \| None` | `None` | Minimum string character length boundary required to retain a record. |
| `max_chars` | `int \| None` | `None` | Maximum string character length boundary (`None` = unbounded). |
| `min_words` | `int \| None` | `None` | Minimum whitespace-separated word count threshold. |
| `min_entropy` | `float \| None` | `None` | Minimum Shannon character entropy threshold to reject low-variety text. |
| `max_repetition_ratio` | `float \| None` | `None` | Maximum allowed repetitive n-gram fraction threshold. |
| `max_symbol_ratio` | `float \| None` | `None` | Maximum allowed ratio of non-alphanumeric non-whitespace symbols to total non-whitespace characters (`symbols / visible`). |
| `min_byte_len` | `int \| None` | `None` | Minimum UTF-8 byte length boundary. |
| `max_byte_len` | `int \| None` | `None` | Maximum UTF-8 byte length boundary (`None` = unbounded). |
| `truncate_over_max` | `bool` | `False` | Truncates strings exceeding `max_byte_len` instead of rejecting them. |
| `json_extract_key` | `str \| None` | `None` | Extracts a specific JSON field from raw string records before processing. |
| `deduplicator` | `StreamDeduplicator \| None` | `None` | Active exact deduplication SwissTable instance with WAL persistence. |
| `commit_dedup` | `bool` | `False` | Automatically commits SwissTable deduplication state to WAL upon batch processing. |

`FusedPipeline` also provides `process_indexed(records, *, include_dedup=True, batch_id=1) -> tuple[LuneString, list[int]]` to return surviving strings alongside their original input indices, and a functional wrapper `fused_process_batch(records, ...)`.

---

### 3. `LuneString` (Deprecated Alias: `StringTensor`)

Dual-layout string container bridging 16-byte `StringView16` CPU processing, Apache Arrow C-Data Interface (`__arrow_c_array__`), and flat GPU offset/payload buffers (`StringTensor` remains available as a deprecated alias until `2.5.0`):

```python
tensor = pipeline(["Sample text line 1", "Sample text line 2"])

length: int = len(tensor)
first_item: str = tensor[0]

polars_series = tensor.to_polars()
arrow_array = tensor.to_arrow()
offsets_cpu, payload_cpu = tensor.to_numpy_gpu()
# offsets_gpu, payload_gpu = tensor.to_torch_gpu(device="cuda")
```

| Member | Type / Return Type | Description |
| :--- | :--- | :--- |
| `LuneString(items=None)` | `LuneString` | Constructs a dual-layout string container from `Sequence[str]`, raw FFI buffer, or empty (`None`). |
| `from_list(strings)` / `from_numpy(array)` / `from_arrow(array)` | `LuneString` | Class methods constructing a `LuneString` from Python lists, NumPy string arrays, or Arrow arrays. |
| `from_gpu_buffers(offsets, payload)` | `LuneString` | Class method reconstructing a `LuneString` from contiguous offset and UTF-8 byte buffers. |
| `__arrow_c_array__(requested_schema=None)` | `tuple[PyCapsule, PyCapsule]` | Arrow C-Data Interface export (`Utf8View`) consumed directly by PyArrow and Polars. |
| `to_polars()` | `polars.Series` | Exports to a Polars Series via Arrow PyCapsule (`pip install "luminamoon[data]"`). |
| `to_arrow(zero_copy=True)` | `pyarrow.Array` | Exports to a PyArrow array via Arrow PyCapsule with offset/payload buffer fallback (`zero_copy=True`), or copies from Python strings (`zero_copy=False`). |
| `to_numpy_gpu()` | `tuple[np.ndarray, np.ndarray]` | Exports flat `uint32` offset array and contiguous `uint8` UTF-8 byte buffer. |
| `to_torch_gpu(device="cpu")` | `tuple[torch.Tensor, torch.Tensor]` | Converts contiguous offsets (`torch.int32`) and UTF-8 payload (`torch.uint8`) into PyTorch tensors on the requested `device`. |
| `to_gpu_buffers()` / `to_offsets()` / `to_payload()` | `tuple[bytes, bytes]` / `list[int]` / `bytes` | Exports raw offset/payload byte buffers or Python offset list. |
| `get(index)` / `to_list()` | `str \| None` / `list[str]` | Reads a single string safely by index or materializes all items as Python strings. |
| `lengths()` / `total_bytes()` | `list[int]` / `int` | Returns per-string UTF-8 byte lengths and total payload size in bytes. |
| `is_inlined_mask()` / `inlined_count` / `heap_count` | `list[bool]` / `int` / `int` | Inspects which entries ($\le 12$ bytes) are stored inline inside `StringView16` vs heap-backed. |
| `filter_by_length(min_len=None, max_len=None)` | `LuneString` | Returns a filtered `LuneString` keeping strings within the given byte-length bounds. |
| `filter_by_prefix(prefix)` | `LuneString` | Returns a filtered `LuneString` matching the given UTF-8 prefix. |
| `hash_all()` | `list[int]` | Computes 64-bit hashes across all entries in parallel. |

---

### 3.1. `.lune` Containers, `LuneImage`, Tokenizers & Distributed Prefetching

| Component | Key Methods / Parameters | Description |
| :--- | :--- | :--- |
| `LuneWriter` / `LuneReader` / `is_lune_file` | `modality="text"\|"tokens"\|"image"\|"raw_rgb"\|"multimodal"`, `codec="lz4"\|"zstd"\|"none"`, `write_text_block`, `write_text_blocks_parallel`, `finish()`, `read_text_block`, `read_text_blocks_parallel` | Seekable binary `.lune` container with CRC32-checked block index, atomic rename on commit, and automatic temp-file cleanup on exception inside `__exit__`. |
| `LuneImage` | `from_numpy(arr)`, `to_numpy()`, `from_torch(tensor)`, `to_torch(layout="nhwc", pin_memory=False)`, `nbytes` | Contiguous RGB image batch backed by Rust storage. |
| `PackedByteTensor` | `from_lune_string(ls)`, `from_strings(items)`, `to_dense(pad_value=0, max_len=None)`, `to(device)`, `to_lune_string()`, `ascii_lower()`, `byte_histogram()`, `hash64()` | Flat variable-length `uint8` byte tensor with optional Triton CUDA kernels. |
| `FastBPETokenizer` | `train(texts, vocab_size, *, superbpe_transition_vocab=None)`, `from_tiktoken_file`, `from_json`, `to_json`, `encode_batch_to_numpy`, `encode_with_offsets` | Rust BPE/SuperBPE tokenizer over `LuneString` using linear-time `BacktrackBpe` with $O(N \log N)$ fallback. |
| `UnigramTokenizer` | `train(texts, vocab_size=8000, *, lowercase=False, remove_extra_whitespaces=False)`, `from_spm_model`, `from_json`, `to_json`, `sample_encode` | Rust SentencePiece / Unigram LM tokenizer with Double-Array Viterbi and Kudo (2018) FFBS subword regularization. |
| `PreTensorPrefetcher` | `PreTensorPrefetcher(source, *, device=None, prefetch_ram=8, prefetch_gpu=2, transform=None, pin_memory=None)`, `close()` | Dual-stage background RAM-to-GPU prefetcher (`device=None` auto-selects CUDA if available, else CPU) with shutdown wake-up sentinel. |
| `DistributedShardPlanner` & `ShardDescriptor` | `ShardDescriptor(uri, num_blocks, total_rows=0)`, `rank`, `world_size`, `state_dict()`, `load_state_dict()` | $O(1)$-memory Feistel-permuted distributed shard planner with topology-checked checkpoints. |

---

### 4. `StateTracker` & `StreamCoordinate` (256-Byte `LMDL v2` Ping-Pong Checkpoint Recovery)

Dual-slot metadata management with IEEE CRC32 verification, `consumed_tokens` tracking, and $O(\Delta)$ `.dedup` WAL persistence:

```python
from luminamoon.data import StateTracker

tracker = StateTracker("./cache/train.meta")
tracker.consumed_tokens = 65536
tracker.update(
    shard_id=0,
    byte_offset=4096,
    row_group_idx=0,
    page_idx=0,
    row_offset_in_page=150,
    global_row_idx=4800,
    batch_id=150,
)
coord = tracker.commit(batch_id=150)
coord = tracker.read()
```

#### `StateTracker` Parameters, Properties & Methods

| Member | Type / Signature | Default / Notes | Description |
| :--- | :--- | :--- | :--- |
| `meta_path` | `str \| Path` | *(Required)* | Path to the 256-byte `LMDL v2` dual-slot checkpoint file (parent directories are created automatically). |
| `committed_batch_id` | `int` (read-only) | `0` initially | Last atomically committed `batch_id`. |
| `consumed_tokens` | `int` (read/write) | `0` initially | Cumulative consumed token count stored in the CRC32-protected checkpoint header. |
| `read()` | `-> StreamCoordinate` | | Reads the latest valid Ping-Pong coordinate from disk. |
| `update(...)` | `(shard_id=0, byte_offset=0, row_group_idx=0, page_idx=0, row_offset_in_page=0, global_row_idx=0, batch_id=1)` | | Stages an in-flight coordinate update in RAM for `batch_id`. |
| `commit(batch_id=1)` | `-> StreamCoordinate` | | Atomically writes the staged coordinate for `batch_id` into alternating Slot A/B. |
| `commit_up_to(batch_id=1)` | `-> StreamCoordinate` | | Atomically and idempotently commits all staged batches with ID at most `batch_id`. |
| `rollback(batch_id=1)` / `rollback_all()` | `-> StreamCoordinate` | | Discards one staged batch or all uncommitted staged coordinates from RAM. |
| `state_dict()` / `load_state_dict(state)` | `-> dict[str, Any]` / `None` | | Exports or restores coordinate fields alongside `committed_batch_id` and `consumed_tokens`. |

#### `StreamCoordinate` Fields & Methods

| Field / Method | Type / Signature | Default | Description |
| :--- | :--- | :--- | :--- |
| `shard_id` | `int` | `0` | Active dataset shard index. |
| `byte_offset` | `int` | `0` | Byte offset within the current shard file. |
| `row_group_idx` | `int` | `0` | Active Parquet row-group index. |
| `page_idx` | `int` | `0` | Active page index inside the row group. |
| `row_offset_in_page` | `int` | `0` | Row offset within the active page. |
| `global_row_idx` | `int` | `0` | Monotonic global row index across the stream. |
| `to_bytes()` / `from_bytes(raw)` / `to_dict()` | `-> bytes` / `StreamCoordinate` / `dict` | | Serializes/deserializes the 32-byte binary coordinate or converts it to a Python dictionary. |

---

### 5. Modular Preprocessing, Quality, Deduplication & Serialization

```python
from luminamoon.data import (
    TextCleaner,
    QualityFilter,
    StreamDeduplicator,
    MinHashDeduplicator,
    PIIMasker,
    data_cpu_isa,
)

isa: str = data_cpu_isa()  # 'AVX-512', 'AVX2', 'NEON', or 'SCALAR'
cleaner = TextCleaner(trim_whitespace=True, normalize_newlines=True)
qfilter = QualityFilter.for_pretraining()   # or QualityFilter.for_fineweb()
dedup = StreamDeduplicator(wal_path="./cache/dedup.dedup")
minhash = MinHashDeduplicator(threshold=0.85, k_shingle=5, num_perm=64)
masker = PIIMasker()
```

#### `TextCleaner` Parameters (`clean_single`, `clean_batch`, `clean_text`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `trim_whitespace` | `bool` | `True` | Strips leading and trailing Unicode whitespace. |
| `normalize_newlines` | `bool` | `True` | Converts `\r\n` and `\r` to `\n`. |
| `min_byte_len` | `int \| None` | `None` | Rejects records shorter than this UTF-8 byte length. |
| `max_byte_len` | `int \| None` | `None` | Maximum UTF-8 byte length (`None` = unbounded). |
| `truncate_over_max` | `bool` | `False` | Truncates on UTF-8 character boundary instead of rejecting records above `max_byte_len`. |
| `json_extract_key` | `str \| None` | `None` | Optional JSON field or dotted path extracted from raw JSON-line records. |

#### `QualityFilter` Parameters (`is_high_quality`, `metrics`, `filter_batch`, `filter_flags`)

| Parameter | Type | Default | Preset Defaults (`for_pretraining` / `for_fineweb`) | Description |
| :--- | :--- | :--- | :--- | :--- |
| `min_chars` | `int \| None` | `None` | `20` / `20` | Minimum character count. |
| `max_chars` | `int \| None` | `None` | `None` / `None` | Maximum character count (`None` = unbounded). |
| `min_words` | `int \| None` | `None` | `3` / `3` | Minimum whitespace-separated word count. |
| `min_entropy` | `float \| None` | `None` | `2.5` / `2.5` | Minimum Shannon character entropy ($H = -\sum p \log_2 p$). |
| `max_repetition_ratio` | `float \| None` | `None` | `0.35` / `0.35` | Maximum trigram/word-level repetition ratio. |
| `max_symbol_ratio` | `float \| None` | `None` | `0.30` / `0.30` | Maximum symbol-to-visible-character ratio (`symbols / visible`). |
| `min_punct_line_ratio` | `float \| None` | `None` | `None` / `0.12` | Minimum fraction of lines ending in terminal punctuation (FineWeb heuristic). |
| `max_dup_line_char_ratio` | `float \| None` | `None` | `None` / `0.10` | Maximum fraction of characters belonging to duplicate lines (FineWeb heuristic). |
| `max_short_line_ratio` | `float \| None` | `None` | `None` / `0.67` | Maximum fraction of short lines (FineWeb heuristic). |
| `fineweb_heuristics` | `bool` | `False` | `False` / enabled | Applies default FineWeb line-level thresholds to any unset line-ratio parameter. |

#### `StreamDeduplicator`, `MinHashDeduplicator`, & `PIIMasker` Parameters

| Class | Parameter / Member | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `StreamDeduplicator` | `wal_path` | `str \| Path \| None` | `None` | Optional path to the $O(\Delta)$ `LMWL v2` `.dedup` write-ahead log. |
| `StreamDeduplicator` | `initial_hashes` | `Sequence[int] \| None` | `None` | Optional pre-loaded hash sequence seeded into the SwissTable. |
| `StreamDeduplicator` | `max_capacity` | `int \| None` | `None` | Optional entry cap (`None` = unbounded). |
| `StreamDeduplicator` | Key properties / methods | | | `count`; `compute_hash`, `compute_hash_128`, `is_seen`, `is_unique`, `filter_batch`, `commit`, `commit_up_to`, `rollback`, `clear_staged`, `clear_all`, `save_wal`, `load_wal`, `truncate_wal`, `set_wal_path`, `export_hashes`, `state_dict`, `load_state_dict`. |
| `MinHashDeduplicator` | `threshold` | `float` | `0.85` | Approximate Jaccard similarity cutoff clamped to `[0.0, 1.0]` (`NaN` defaults to `0.85`; LSH banding clamps to `[0.05, 0.99]`). |
| `MinHashDeduplicator` | `k_shingle` | `int` | `5` | Character shingle length used for MinHash signatures. |
| `MinHashDeduplicator` | `num_perm` | `int` | `64` | Number of MinHash permutations (controls LSH banding). |
| `MinHashDeduplicator` | Key properties / methods | | | `num_bands`, `rows_per_band`, `count`; `is_unique`, `similarity`, `filter_batch`, `clear`. |
| `PIIMasker` | `mask_emails` | `bool` | `True` | Replaces email addresses with `[EMAIL]`. |
| `PIIMasker` | `mask_ips` | `bool` | `True` | Replaces IP addresses with `[IP]`. |
| `PIIMasker` | `mask_api_keys` | `bool` | `True` | Replaces detected secret/API key patterns. |
| `PIIMasker` | `mask_cards` | `bool` | `True` | Replaces payment card numbers (Luhn-checked when `validate_luhn=True`). |
| `PIIMasker` | `mask_phones` | `bool` | `False` | Opt-in phone number masking (`False` by default to avoid mangling numeric IDs/code). |
| `PIIMasker` | `validate_luhn` | `bool` | `True` | Requires valid Luhn checksum before masking candidate card numbers. |
| `PIIMasker` | Key methods | | | `mask(text)`, `mask_batch(texts)` (plus functional `mask_pii(text, ...)`). |

#### Columnar Serialization & Utility Functions

| Function | Signature | Description |
| :--- | :--- | :--- |
| `serialize_to_parquet` | `(columns, output_path=None, hf_image_struct=True) -> bytes` | Serializes column dict/sequence to ZSTD Parquet (encoding image bytes as Hugging Face `{bytes, path}` struct when `hf_image_struct=True`). |
| `serialize_to_arrow` | `(columns, output_path=None) -> bytes` | Serializes columns to Apache Arrow IPC (`ARROW1`) bytes and optionally writes `output_path`. |
| `serialize_to_jsonl` | `(columns, output_path=None) -> bytes` | Serializes columns to newline-delimited JSON bytes and optionally writes `output_path`. |
| `data_cpu_isa` | `() -> str` | Returns detected Data Engine SIMD ISA (`"AVX-512"`, `"AVX2"`, `"NEON"`, or `"SCALAR"`). |
| `hash_record` | `(record: str \| bytes) -> int` | Computes fast 64-bit record hash. |
| `jaccard_similarity` | `(text_a, text_b, k_shingle=5, num_perm=64) -> float` | Estimates Jaccard similarity via MinHash signatures. |
| `suggest_closest_matches` | `(target, candidates, max_suggestions=3) -> list[str]` | Damerau-Levenshtein typo suggestion helper. |

---

### 6. Low-Level Resumable Pipeline, Token Ring Buffer & Collate Adapters

```python
from luminamoon.data import ResumablePipeline, TokenRingBuffer, create_resumable_collate

pipe = ResumablePipeline(
    source=raw_data_iterable,
    fused_pipeline=pipeline,
    batch_size=64,
    prefetch_batches=4,
    checkpoint_path="./cache/train.meta",
)
for batch in pipe:
    pipe.commit()

collate_fn = create_resumable_collate(
    fused_pipeline=pipeline,
    return_lune_string=True,
)

ring = TokenRingBuffer(
    source=raw_data_iterable,
    tokenizer=my_tokenizer,
    batch_size=8,
    seq_len=1024,
    tokenizer_batch_size=256,
    token_dtype="int32",  # "int64" (default), "int32", or "uint16"
)
```

#### `ResumablePipeline` Constructor Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `source` | `Iterable[Any]` | *(Required)* | Raw record iterable (strings or dictionaries). |
| `checkpoint_path` | `str \| Path \| None` | `None` | Optional path to `StateTracker` `.meta` checkpoint file. |
| `cleaner` | `TextCleaner \| None` | `None` | Individual `TextCleaner` stage (mutually exclusive with `fused_pipeline`). |
| `quality_filter` | `QualityFilter \| None` | `None` | Individual `QualityFilter` stage (mutually exclusive with `fused_pipeline`). |
| `deduplicator` | `StreamDeduplicator \| None` | `None` | Optional exact deduplicator synchronized with `commit()`. |
| `minhash` | `MinHashDeduplicator \| None` | `None` | Optional MinHash near-duplicate filter. |
| `masker` | `PIIMasker \| None` | `None` | Optional PII masker stage. |
| `fused_pipeline` | `FusedPipeline \| None` | `None` | Fused Rust SIMD cleaner + quality + dedup stage (cannot be combined with `cleaner`/`quality_filter`). |
| `text_key` | `str` | `"text"` | Dictionary field key when `source` yields mappings. |
| `batch_size` | `int` | `64` | Number of surviving records per yielded batch (clamped to $\ge 1$). |
| `prefetch_batches` | `int` | `0` | Background prefetch queue depth (`0` runs synchronously). |
| `return_lune_string` | `bool` | `False` | Yields `LuneString` instead of `list[str]` (`return_string_tensor` is kept as a deprecated alias until `2.5.0`). |
| `rank` | `int` | `0` | Worker shard index (`0` to `world_size - 1`). |
| `world_size` | `int` | `1` | Total shard count ($> 0$). |

Public members on `ResumablePipeline`: `start_coordinate` (property returning `StreamCoordinate | None`), `commit()`, `state_dict()`, and `load_state_dict(state)`.

#### `TokenRingBuffer` Constructor Parameters & Members

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `source` | `Iterable[Any] \| None` | `None` | Optional producer iterable (when `None`, feed tokens manually via `push()`). |
| `capacity_tokens` | `int` | `1_000_000` | Circular host-RAM ring capacity in tokens ($> 0$). |
| `auto_prefill_tokens` | `int` | `500_000` | Warmup token count waited on before returning from `__init__` when `source` is given (clamped to `capacity_tokens`). |
| `batch_size` | `int` | `4` | Default batch size for `next_batch()` / `pop_batch()` and iteration. |
| `seq_len` | `int` | `2048` | Default sequence length per row (`next_batch()` yields `(x, y)` shifted pairs of shape `(batch_size, seq_len)`). |
| `tokenizer` | `Any \| None` | `None` | Tokenizer used by the background producer when `source` yields text records. |
| `text_key` | `str` | `"text"` | Mapping key extracted when `source` yields dicts. |
| `eos_token_id` | `int \| None` | `None` | Optional EOS token appended between documents. |
| `pin_memory` | `bool` | `True` | Uses double-buffered pinned host memory for asynchronous CUDA transfers when CUDA is available. |
| `device` | `Any \| None` | `None` | Optional target PyTorch device for yielded batches. |
| `producer_chunk_tokens` | `int` | `16_384` | Token chunk size pushed per producer write cycle. |
| `tokenizer_batch_size` | `int` | `256` | Number of raw text documents batched per tokenizer call in the background thread. |
| `token_dtype` | `str \| np.dtype` | `"int64"` | Host ring storage dtype: `"int64"`, `"int32"`, or `"uint16"` (reduces host RAM and PCIe transfer volume). |
| `prefill_timeout` | `float \| None` | `30.0` | Timeout in seconds for the initial `auto_prefill_tokens` warmup barrier. |

Public members on `TokenRingBuffer`: properties `available_tokens`, `total_read_tokens`, `is_eof`; methods `push(tokens)`, `mark_eof()`, `wait_for_prefill(target_tokens=None, timeout=30.0)`, `pop_tokens(num_tokens, *, timeout=None)`, `next_batch(...)`, `pop_batch(...)`, and `close()`.

#### `create_resumable_collate` Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `cleaner` | `TextCleaner \| None` | `None` | Optional `TextCleaner` stage. |
| `quality_filter` | `QualityFilter \| None` | `None` | Optional `QualityFilter` stage. |
| `deduplicator` | `StreamDeduplicator \| None` | `None` | Optional `StreamDeduplicator` stage. |
| `minhash` | `MinHashDeduplicator \| None` | `None` | Optional `MinHashDeduplicator` stage. |
| `masker` | `PIIMasker \| None` | `None` | Optional `PIIMasker` stage. |
| `fused_pipeline` | `FusedPipeline \| None` | `None` | Optional `FusedPipeline` replacing separate cleaner/quality stages. |
| `tokenizer` | `Any \| None` | `None` | Optional tokenizer invoked on curated strings. |
| `text_key` | `str` | `"text"` | Dictionary field key for mapping records. |
| `max_length` | `int \| None` | `None` | Maximum tokenized sequence length passed to `tokenizer`. |
| `padding` | `bool \| str` | `True` | Padding mode forwarded to `tokenizer`. |
| `truncation` | `bool` | `True` | Truncation flag forwarded to `tokenizer`. |
| `return_tensors` | `str` | `"pt"` | Tensor format forwarded to `tokenizer` (`"pt"`, `"np"`, etc.). |
| `return_lune_string` | `bool` | `False` | Returns a `LuneString` instead of `list[str]` when `tokenizer=None` (`return_string_tensor` is kept as a deprecated alias until `2.5.0`). |
| `filter_fn` | `Callable[[str], bool] \| None` | `None` | Optional custom predicate applied after curation stages. |

---

## Part III: Neural Network Components (`luminamoon.nn`) & CLI (`luminamoon.cli`)

### 1. Core `luminamoon.nn` Exports (PyTorch & Standalone NumPy)

Stateful modules below also accept optional `device=None, dtype=None` keyword arguments when PyTorch is installed (except parameterless `RaTanh` and `RaGELU`).

| Component / Function | Complete Signature | Behavior |
| :--- | :--- | :--- |
| `RaNorm` | `RaNorm(normalized_shape, eps=1e-6, elementwise_affine=True, bias=False, device=None, dtype=None)` | Square-root-free $L_1$ token normalization ($x / (\mathrm{mean}(\lvert x \rvert) + \epsilon)$). |
| `L1BatchNorm2d` | `L1BatchNorm2d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)` | 2D L1-Norm (MAD) batch normalization (Wu et al. 2019, Alg. 1) with `fold_into_conv(conv)`. (`RaBatchNorm2d` remains as a deprecated alias until `2.5.0`.) |
| `DynamicRaTanh` | `DynamicRaTanh(normalized_shape, *, alpha_init=0.5, shift_init=0.0, learnable_shift=True, b=1.0, elementwise_affine=True, bias=True, device=None, dtype=None)` | Normalization-free rational tanh layer (`weight * ra_tanh(alpha * x + shift; b) + bias`). |
| `RaTanh` / `ra_tanh` | `RaTanh(b=1.0)` / `ra_tanh(x, b=1.0)` | Rational hyperbolic tangent bounded on $(-b, b)$. |
| `RaGELU` / `ra_gelu` / `pos_ra_gate` | `RaGELU()` / `ra_gelu(x)` / `pos_ra_gate(z, b=1.0)` | Rational GELU and strictly positive rational gate on $(0, 1)$. |
| `RaSwiGLU` / `ra_swiglu` | `RaSwiGLU(in_features, hidden_features=None, out_features=None, bias=False, b=1.0, device=None, dtype=None)` / `ra_swiglu(gate, up, b=1.0)` | Rational SwiGLU FFN block (default `hidden_features = int(in_features * 8 / 3)`). |
| `RaGLU` / `ra_glu` | `RaGLU(in_features, hidden_features=None, out_features=None, bias=False, b=1.0, device=None, dtype=None)` / `ra_glu(gate, up, b=1.0)` | Hard-bounded Rational GLU FFN block (`RaTanh(gate; b) * up`). |
| `RaAttention` / `ra_attention` | `RaAttention(dim, num_heads=8, num_kv_heads=None, qkv_bias=False, qk_norm=False, attn_drop=0.0, proj_drop=0.0, is_causal=False, scale=None, ra_scale=0.0625, q_chunk_size=None, device=None, dtype=None)` / `ra_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, ra_scale=0.0625, q_chunk_size=None, doc_ids=None)` | MHA/GQA tiled rational attention supporting packed-sequence `doc_ids` (`forward(x, attn_mask=None, doc_ids=None)`), additive float masks, and boolean masks (`True` = attend, `False` = mask). |
| `ra_softmax` | `ra_softmax(scores, dim=-1, scale=0.0625)` | Cayley-Padé rational softmax with compact support ($\Delta < 1 / \mathrm{scale}$). |
| `LinearCrossEntropy` / `linear_cross_entropy` | `LinearCrossEntropy(in_features=None, vocab_size=None, *, bias=False, ignore_index=-100, reduction="mean", label_smoothing=0.0, logit_scale=1.0, chunk_size=None, save_logits=False, device=None, dtype=None)` / `linear_cross_entropy(x, weight, target, bias=None, *, ignore_index=-100, reduction="mean", label_smoothing=0.0, logit_scale=1.0, chunk_size=None, save_logits=False)` | Chunked fused linear projection + cross-entropy loss (`save_logits=True` trades memory for faster backward). |
| `RaMoE` / `permute_tokens_by_expert` | `RaMoE(in_features, hidden_features=None, out_features=None, num_experts=8, top_k=2, *, num_shared_experts=0, shared_expert_hidden_features=None, expert_type="ra_swiglu", router_gate="ra_softmax", b=1.0, ra_scale=0.0625, router_logit_bound=None, loss_free_balance=False, bias_update_speed=0.001, bias=False, aux_loss_coef=None, return_aux_loss=False, device=None, dtype=None)` / `permute_tokens_by_expert(x_2d, top_indices, top_weights, num_experts)` | Packed 3D-weight Mixture-of-Experts with grouped GEMM, optional `router_logit_bound` (`ra_tanh`), auxiliary-loss-free load balancing (`loss_free_balance=True`, `update_expert_bias(counts)`), and `eval_expert(expert_idx, x_e)`. `aux_loss_coef=None` resolves to `0.0` when `loss_free_balance=True` else `0.01`. |

### 2. Extended PyTorch Modules (Position, Latent Attention, Reversible Blocks, & Memory)

These modules require PyTorch (`ImportError` if PyTorch is absent).

#### Position (`QRoPE`, `DistanceDecayBias`, `Sinusoidal3DEmbedding`)

| Class / Function | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `QRoPE` | `head_dim` | `int` | `32` | Per-head dimension (`head_dim % 4 == 0`) for $\mathrm{Spin}(4)$ double-quaternion rotation. |
| `QRoPE` | `max_seq_len` | `int` | `4096` | Initial trig table length (auto-grows on longer tensor offsets up to cache cap). |
| `QRoPE` | `base` | `float` | `10000.0` | Geometric frequency base for rotary angles. |
| `QRoPE` | `freq_ratio` | `float` | `0.6180339887498949` | Right-to-left quaternion frequency ratio (golden ratio conjugate by default). |
| `QRoPE` / `qrope` | Methods / functional | | | `forward(x, offset=0)`, `apply_qk(q, k, offset=0)` (single-launch CUDA QK kernel), `qrope(x, cos_l, sin_l, cos_r, sin_r)`. |
| `DistanceDecayBias` | `num_heads` | `int` | `8` | Total number of attention heads. |
| `DistanceDecayBias` | `hub_size` | `int` | `0` | Number of prefix hub tokens receiving optional hub damping. |
| `DistanceDecayBias` | `num_hub_heads` | `int \| None` | `None` | Heads attending to prefix hub tokens (`None` defaults internally). |
| `DistanceDecayBias` | `min_slope` / `max_slope` | `float` | `0.01` / `0.45` | Linearly spaced range of per-head distance decay slopes (`slopes` property). |
| `DistanceDecayBias` | `mode` | `Literal["linear", "rational"]` | `"linear"` | Decay curve: linear ($-s \cdot d$) or rational ($-\log(1 + s \cdot d)$). |
| `DistanceDecayBias` | `learnable` | `bool` | `False` | Makes decay slopes learnable parameters instead of fixed buffers. |
| `DistanceDecayBias` | `min_hub_penalty` / `max_hub_penalty` | `float` | `0.75` / `2.5` | Penalty range applied to prefix hub positions when `hub_size > 0`. |
| `DistanceDecayBias` | Methods | | | `forward(seq_len, num_all, device, dtype, is_dense_with_hub=True, has_past_kv=False)`, `bias_for_positions(q_positions, total_len, device, dtype)`. |
| `Sinusoidal3DEmbedding` | `dim` / `theta` | `int` / `float` | *(Req.)* / `10000.0` | Even embedding dimension (`dim >= 6`) and wavelength base; `forward(p_z, p_y, p_x, dtype=None)`. |

#### Latent & Slot Attention (`LatentKVAttention`, `SlotCrossAttention`, Backend Context)

| Class / Function | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `LatentKVAttention` | `dim` | `int` | *(Required)* | Model hidden width. |
| `LatentKVAttention` | `num_heads` | `int` | `8` | Number of attention heads. |
| `LatentKVAttention` | `head_dim` | `int \| None` | `None` | Per-head width (`None` uses `dim // num_heads`, must satisfy `head_dim % 4 == 0` for `QRoPE`). |
| `LatentKVAttention` | `kv_latent_dim` | `int \| None` | `None` | Compressed KV latent bottleneck dimension. |
| `LatentKVAttention` | `hub_size` / `num_hub_heads` | `int` / `int \| None` | `0` / `None` | Prefix hub token count and hub-attending head count. |
| `LatentKVAttention` | `bias_mode` | `Literal["linear", "rational", "none"]` | `"linear"` | `DistanceDecayBias` mode (`"none"` keeps FlashAttention/cuDNN fast path eligible). |
| `LatentKVAttention` | `attention_backend` | `AttentionBackend` | `"auto"` | `"auto"`, `"sdpa"`, `"ra"`, `"flash"`, `"cudnn"`, `"fa3"`, or `"flex"`. |
| `LatentKVAttention` | `attention_fn` | `Callable \| None` | `None` | Optional custom attention callable overriding `attention_backend`. |
| `LatentKVAttention` | `cache_mode` | `Literal["latent", "kv"]` | `"latent"` | Incremental decode cache format (`"latent"` for smaller memory, `"kv"` for lower latency). |
| `LatentKVAttention` | `max_seq_len` / `eps` | `int` / `float` | `4096` / `1e-6` | Initial `QRoPE` cache length and `QK-RaNorm` epsilon. |
| `LatentKVAttention` | `forward(...)` | | | `forward(x, past_kv=None, is_dense_with_hub=True, cache_position=None, attn_mask=None) -> (out, next_kv)`. |
| `SlotCrossAttention` | `dim` / `num_heads` | `int` | *(Req.)* / `8` | Hidden dimension and cross-attention head count. |
| `SlotCrossAttention` | `num_terminals` / `slots_per_terminal` | `int` | `16` / `4` | Terminal count and orthogonally initialized query slots per terminal. |
| `SlotCrossAttention` | `attention_backend` / `attention_fn` / `eps` | | `"auto"` / `None` / `1e-6` | Backend selection, custom callable, and normalization epsilon; `forward(terminal_base, context_states)`. |
| `use_attention_backend` / `get_attention_backend` | `backend` | `AttentionBackend \| Callable` | | Thread-safe `ContextVar` context manager and getter controlling `"auto"` backend resolution. |

#### Reversible Blocks (`ReversibleDKDBlock`, `ReversibleDKDStack`, `ResidualRollout`)

| Class / Function | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ReversibleDKDStack` | `num_layers` | `int` | *(Required)* | Number of stacked DKD blocks (`ReversibleDKDBlock` takes `num_layers=None` and `layer_idx=None` instead). |
| `ReversibleDKDBlock` / `Stack` | `dim` / `num_heads` / `head_dim` / `kv_latent_dim` | `int` / `int \| None` | *(Req.)* / `8` / `None` / `None` | Full hidden width (split into `(q, p)` of `dim // 2`) and internal `LatentKVAttention` dimensions (default `kick_attn=None` halves `head_dim` for `QRoPE` and requires `head_dim % 8 == 0`). |
| `ReversibleDKDBlock` / `Stack` | `hub_size` / `num_hub_heads` | `int` / `int \| None` | `0` / `None` | Prefix hub sizing forwarded to `LatentKVAttention`. |
| `ReversibleDKDBlock` / `Stack` | `dt` | `float` | `0.5` | Symplectic Drift-Kick-Drift integration step size. |
| `ReversibleDKDBlock` / `Stack` | `reversible` | `bool` | `False` | Enables analytic inverse activation recomputation when `selective_type="none"`. |
| `ReversibleDKDBlock` / `Stack` | `selective_type` | `SelectiveReversibleType` | `"none"` | Selective reversibility schedule: `"none"`, `"all"`, `"every"`, `"even"`, `"odd"`, `"first_half"`, `"second_half"`, `"indices"`. |
| `ReversibleDKDBlock` / `Stack` | `every` / `selective_indices` | `int` / `Iterable[int] \| None` | `2` / `None` | Stride for `selective_type="every"` or explicit 0-based layer indices for `"indices"`. |
| `ReversibleDKDBlock` / `Stack` | `compile_block` / `compile_blocks` / `compile_kwargs` | `bool` / `dict \| None` | `False` / `None` | Enables `torch.compile` while preserving `state_dict` keys (`compile_block` on Block, `compile_blocks` on Stack). |
| `ReversibleDKDBlock` / `Stack` | `bias_mode` / `attention_backend` / `attention_fn` / `cache_mode` | | `"linear"` / `"auto"` / `None` / `"latent"` | Attention configuration forwarded to each layer's kick attention. |
| `ReversibleDKDBlock` / `Stack` | `kick_attn` / `drift_ffn` (or `kick_attn_fn` / `drift_ffn_fn`) | `Module \| Callable \| None` | `None` | Custom attention or FFN module (Block) or per-layer factory `fn(layer_idx)` (Stack, e.g., interleaving `RaMoE`). |
| `ReversibleDKDBlock` / `Stack` | `norm_cls` / `ffn_multiple_of` / `eps` | `Callable \| None` / `int` / `float` | `None` / `16` / `1e-6` | Custom normalization constructor (`None` -> `RaNorm`), FFN hidden alignment multiple, and epsilon. |
| `resolve_selective_reversible` | `(layer_idx=None, num_layers=None, *, reversible=False, selective_type="none", every=2, selective_indices=None)` | `-> bool` | | Helper resolving whether a specific layer runs reversibly. |
| `ResidualRollout` | `dim` / `num_steps` / `activation` / `eps` | `int` / `int` / `"ra_tanh" \| "tanh"` / `float` | *(Req.)* / `2` / `"ra_tanh"` / `1e-6` | Weight-tied residual recurrence; `forward(x)`. |

#### Memory & Prefix Hub (`OrthogonalHub`, `DirectiveGate`, `TwoTierMemory`, `CausalMemoryTap`)

| Class / Function | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `OrthogonalHub` | `hub_size` / `dim` / `use_context_gate` / `eps` | `int` / `int` / `bool` / `float` | `128` / `512` / `False` / `1e-6` | $\mathrm{SO}(H)$ float32 Cayley prefix hub; `forward(batch_size, context=None)`, `get_orthogonal_matrix()`. |
| `DirectiveGate` | `dim` / `init_logit_scale` / `eps` | `int` / `float` / `float` | *(Req.)* / `4.0` / `1e-6` | Pre-norm cosine gating and FiLM modulation over chunk summaries; `forward(chunks, directive_tokens=None)`. |
| `TwoTierMemory` | `dim` / `max_l1` / `max_l2` / `num_heads` | `int` | *(Req.)* / `16` / `32` / `4` | Hidden width, Tier-1 fixed slot cap, Tier-2 query-gated slot cap, and multi-head L2 scoring heads. |
| `TwoTierMemory` | `use_projections` / `use_topk` | `bool` | `True` / `True` | Enables Q/K projections and hard top-k selection (`use_topk=False` for soft warmup). |
| `TwoTierMemory` | `threshold` / `temperature` / `memory_dropout` / `eps` | `float` | `0.0` / `0.25` / `0.0` / `1e-6` | Gate score threshold, softmax temperature, training dropout rate, and norm epsilon. |
| `TwoTierMemory` | Methods | | | `encode_keys(chunks)`, `forward(chunks, query=None, *, use_topk=None, cached_keys=None)`. |
| `CausalMemoryTap` | `dim` / `num_heads` / `max_l1` / `max_l2` | `int` | *(Req.)* / `4` / `2` / `4` | Combined `TwoTierMemory` + `DirectiveGate` + `SlotCrossAttention` causal conditioning tap. |
| `CausalMemoryTap` | `num_terminals` / `slots_per_terminal` | `int` | `4` / `2` | Internal `SlotCrossAttention` terminal and slot dimensions. |
| `CausalMemoryTap` | `memory_dropout` / `attention_backend` / `attention_fn` / `eps` | | `0.15` / `"auto"` / `None` / `1e-6` | Training memory dropout (keeps cold-start `past_chunks=None` in distribution), backend settings, and epsilon. |
| `CausalMemoryTap` | `forward(...)` | | | `forward(x, past_chunks=None, *, cached_keys=None, is_continuation=None)`. |
| `assert_causal_no_leak` | `(fn, sample_input, *, atol=0.0, token_dim=1, raise_on_leak=True) -> float` | | | Perturbs the last token along `token_dim` and returns max drift on earlier positions $0 \dots S - 2$. |

### 3. Runtime Backend Introspection Helpers (`luminamoon.nn`)

| Function | Return Type | Description |
| :--- | :--- | :--- |
| `is_torch_available()` | `bool` | `True` when PyTorch is importable. |
| `is_numpy_available()` | `bool` | `True` when NumPy is importable. |
| `is_triton_available()` | `bool` | `True` when Triton JIT is importable on the current host. |
| `is_rust_simd_available()` | `bool` | `True` when the compiled Rust SIMD optimizer extension is loaded. |
| `is_cubecl_available()` | `bool` | `True` when optional CubeCL GPU acceleration is compiled in and available. |

See [Neural Network Components](../nn/README.md) for architecture diagrams, standalone NumPy behavior, and PyTorch pipeline examples.

### 4. Command-Line Interface (`luminamoon` / `luminamoon.cli`)

```bash
luminamoon --help                                  # Full API, parameter, and hardware reference
luminamoon --topic=optimizer --output=help.txt     # Save a specific section (all|optimizer|luminav|nn|data|migration|hardware)
luminamoon --output=help.txt --quiet --no-hardware # Write silently without hardware probe
luminamoon --version                               # Print package version and LuminaV MATH_VERSION
luminamoon doctor [--benchmark --steps 7 --measure-last 2]  # Live micro-probes + optional backend benchmark
luminamoon setup triton [--dry-run] [--yes]        # Opt-in OS-aware installer helper (triton-windows on Windows)
```

| Subcommand / Flag | Default | Allowed Values | Description |
| :--- | :--- | :--- | :--- |
| `-h`, `--help` | `False` | Flag | Prints API, parameter, and default-value documentation. |
| `-t`, `--topic TOPIC` | `"all"` | `"all"`, `"optimizer"`, `"luminav"`, `"nn"`, `"data"`, `"migration"`, `"hardware"` | Selects the documentation section to print or save. |
| `-o`, `--output FILE` | `None` | File path | Writes documentation output to a UTF-8 file. |
| `-q`, `--quiet` | `False` | Flag | Suppresses stdout when `--output` is provided. |
| `--no-hardware` | `False` | Flag | Skips live hardware capability probing. |
| `-V`, `--version` | `False` | Flag | Prints package version and `LuminaV.MATH_VERSION`. |
| `doctor` | | `--benchmark`, `--steps` (`7`), `--measure-last` (`2`) | Runs live backend micro-probes and optional steady-state backend benchmark. |
| `setup TARGET` | | `TARGET`: `"triton"`, `"gpu"`, `"cubecl"`; `-y`/`--yes`, `--dry-run` | Opt-in OS-aware backend installer helper (`--dry-run` prints the command without installing). |

In Python, call `luminamoon.help(topic="all", *, output=None, print_out=True, include_hardware=True)` or `LuminaV.help()`.
