from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

from . import constants as _c
from ._fp16_fused_step import step_luminav_with_grad_scale, validate_fp16_fused_fields
from .autotune import _UNSET, _UnsetType, apply_tuning_to_defaults
from .backends import (
    benchmark_backends as _benchmark_backends, dispatch_cpu_batch, prewarm_all_configs,
    probe_all_backends, resolve_auto_execution, step_gpu_group, step_numpy_group,
)
from .buckets import build_contiguous_buckets, step_fused_buckets, sync_or_rebuild_fused_buckets
from .config import (
    BoundType, BufferMode, ExecutionMode, MasterWeights, MomentumType, VarianceType,
    build_rust_config, compute_group_sig, is_dual_buffer, validate_and_normalize_group,
)
from .migration import reject_removed_kwargs, removed_attr_message
from .standalone import ParamStateDict, StandaloneOptimizer
from .state import ensure_param_state, export_state_dict, import_state_dict
from .validation import (
    HAS_NUMPY, HAS_TORCH, _is_contiguous, _make_contiguous,
    _no_grad_decorator, _numel, _validate_supported_dtype, np, torch,
)
from .version import MATH_VERSION

if TYPE_CHECKING:
    from torch.optim import Optimizer as TorchOptimizer
    from .in_backward import InBackwardController

    OptimizerBase = TorchOptimizer
    _luminamoon_rs: Any = None

    class _LuminaVMeta(type):
        def __getattr__(cls, name: str) -> Any:
            ...
else:
    if HAS_TORCH and torch is not None:
        from torch.optim import Optimizer as TorchOptimizer

        OptimizerBase = TorchOptimizer
    else:
        TorchOptimizer = None
        OptimizerBase = StandaloneOptimizer

    class _LuminaVMeta(type(OptimizerBase)):  # type: ignore[misc]
        def __getattr__(cls, name: str) -> Any:
            msg = removed_attr_message(name)
            if msg is not None:
                raise AttributeError(msg)
            raise AttributeError(f"type object '{cls.__name__}' has no attribute '{name}'")

    try:
        from luminamoon.optimizer import _luminamoon_optimizer_rs as _luminamoon_rs
    except ImportError:
        try:
            import _luminamoon_optimizer_rs as _luminamoon_rs
        except ImportError:
            _luminamoon_rs = None

logger = logging.getLogger("LuminaV")


class LuminaV(OptimizerBase, metaclass=_LuminaVMeta):
    """LuminaV Optimizer: Low-Precision Adaptive Optimizer with Relative Update Bounding.

    Supports Dual-Buffer CLM (`buffer=2`), Single-Buffer TD-CLM (`buffer=1`),
    and Buffer T `tanh`-free modes (`buffer="t1"`, `buffer="t2"`) across
    PyTorch (`torch.Tensor`) and standalone NumPy (`np.ndarray`) parameters.
    """

    MATH_VERSION: str = MATH_VERSION
    state: Any

    def __init__(
        self, params: Any, lr: Union[float, _UnsetType] = _UNSET,
        betas: Union[Tuple[float, float], _UnsetType] = _UNSET,
        eps: Union[float, _UnsetType] = _UNSET, weight_decay: Union[float, _UnsetType] = _UNSET,
        cautious_weight_decay: Union[bool, _UnsetType] = _UNSET,
        variance_type: Union[VarianceType, _UnsetType] = _UNSET,
        variance_temper: Union[float, _UnsetType] = _UNSET,
        momentum_type: Union[MomentumType, _UnsetType] = _UNSET, tau: Union[float, _UnsetType] = _UNSET,
        lam: Union[float, _UnsetType] = _UNSET, cautious: Union[bool, _UnsetType] = _UNSET,
        cautious_clamp_min: Union[float, _UnsetType] = _UNSET,
        buffer: Union[BufferMode, _UnsetType] = _UNSET,
        stochastic_rounding: Union[bool, _UnsetType] = _UNSET,
        bound: Union[bool, _UnsetType] = _UNSET, bound_type: Union[BoundType, _UnsetType] = _UNSET,
        bound_ratio: Union[float, _UnsetType] = _UNSET, bound_floor: Union[float, _UnsetType] = _UNSET,
        master_weights: Union[MasterWeights, _UnsetType] = _UNSET,
        execution: Union[ExecutionMode, _UnsetType] = _UNSET,
        fused_single_pass: Union[bool, _UnsetType] = _UNSET,
        fuse_tensors: Union[bool, _UnsetType] = _UNSET,
        bucket_cap_mb: Union[float, _UnsetType] = _UNSET,
        prewarm_jit: Union[bool, _UnsetType] = _UNSET,
        ema_decay: Optional[Union[float, str, _UnsetType]] = _UNSET,
        fsdp_sync: bool = _c.DEFAULT_FSDP_SYNC, seed: int = _c.DEFAULT_OPTIMIZER_SEED,
        tuning: Optional[Any] = None,
        cautious_ema_beta: Optional[float] = None, fp16_b_safe_ratio: Optional[float] = None,
        fp16_b_safe_floor: Optional[float] = None, **kwargs: Any,
    ):
        if kwargs:
            reject_removed_kwargs(kwargs)
        defaults: Dict[str, Any] = {
            "lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay,
            "cautious_weight_decay": cautious_weight_decay,
            "variance_type": variance_type, "variance_temper": variance_temper, "momentum_type": momentum_type,
            "tau": tau, "lam": lam, "cautious": cautious, "cautious_clamp_min": cautious_clamp_min,
            "buffer": buffer, "stochastic_rounding": stochastic_rounding,
            "bound": bound, "bound_type": bound_type, "bound_ratio": bound_ratio, "bound_floor": bound_floor,
            "master_weights": master_weights, "execution": execution,
            "fused_single_pass": fused_single_pass, "fuse_tensors": fuse_tensors,
            "bucket_cap_mb": bucket_cap_mb, "prewarm_jit": prewarm_jit,
            "ema_decay": ema_decay, "fsdp_sync": fsdp_sync, "seed": seed,
            "cautious_ema_beta": cautious_ema_beta, "fp16_b_safe_ratio": fp16_b_safe_ratio, "fp16_b_safe_floor": fp16_b_safe_floor,
        }
        tuning_results, tuning_meta, preseeded_exec = apply_tuning_to_defaults(defaults, tuning)

        resolved_ema = defaults["ema_decay"]
        is_auto_ema = resolved_ema is None or (isinstance(resolved_ema, str) and resolved_ema.strip().lower() == "auto")
        validate_and_normalize_group(defaults)
        validate_fp16_fused_fields(defaults)
        if is_auto_ema:
            defaults["ema_decay"] = "auto"

        param_list = list(params)
        if not param_list:
            raise ValueError("optimizer got an empty parameter list")

        first_p = None
        for elem in param_list:
            if isinstance(elem, dict):
                grp_params = elem.get("params")
                if grp_params is not None and not isinstance(grp_params, (list, tuple)):
                    is_single_arr = (HAS_TORCH and torch is not None and isinstance(grp_params, torch.Tensor)) or (
                        HAS_NUMPY and np is not None and isinstance(grp_params, np.ndarray)
                    )
                    grp_params = [grp_params] if is_single_arr else list(grp_params)
                    elem["params"] = grp_params
                if grp_params:
                    first_p = grp_params[0]
                    break
            else:
                first_p = elem
                break
        is_torch = HAS_TORCH and torch is not None and TorchOptimizer is not None and (first_p is None or isinstance(first_p, torch.Tensor))
        self._is_torch_mode = is_torch

        explicit_cap = (bucket_cap_mb is not _UNSET and bucket_cap_mb != _c.DEFAULT_BUCKET_CAP_MB) or any(
            isinstance(g, dict) and "bucket_cap_mb" in g for g in param_list
        )

        if is_torch:
            super().__init__(param_list, defaults)
        else:
            self.defaults = defaults
            self.state = ParamStateDict()
            self.param_groups = []
            self._optimizer_step_pre_hooks = {}
            self._optimizer_step_post_hooks = {}
            p_groups = [{"params": param_list}] if not isinstance(param_list[0], dict) else param_list
            for pg in p_groups:
                self.add_param_group(pg)

        if not isinstance(self.state, ParamStateDict):
            self.state = ParamStateDict(self.state)
        self.seed = int(defaults["seed"])
        self.fuse_tensors: bool = bool(defaults["fuse_tensors"])
        self.bucket_cap_mb: float = float(defaults["bucket_cap_mb"])
        self.prewarm_jit: bool = bool(defaults["prewarm_jit"])
        self._fused_buckets: List[Dict[str, Any]] = []
        self._prewarmed_triton_configs: set = set()
        self._warned_triton_failure = self._warned_non_contiguous = self._warned_rs_missing = False
        self._last_backend: Optional[str] = None
        self.tuning: Optional[Any] = tuning
        self.tuning_info: Optional[Dict[str, Any]] = tuning_meta
        self.benchmark_results: Optional[Dict[str, Any]] = tuning_results
        self._tuned_auto_exec: Optional[ExecutionMode] = preseeded_exec
        self._resolved_auto_exec: Dict[Tuple[Any, ...], ExecutionMode] = {}
        self._active_auto_exec: Optional[ExecutionMode] = None

        if self._is_torch_mode and any(bool(g.get("fuse_tensors", False)) for g in self.param_groups):
            self.fuse_tensors = True
            build_contiguous_buckets(self)
        elif explicit_cap:
            warnings.warn(
                f"LuminaV: 'bucket_cap_mb' was explicitly specified ({self.bucket_cap_mb} MB) "
                "but 'fuse_tensors' is False. Bounded bucket chunking only applies when 'fuse_tensors=True'.",
                UserWarning, stacklevel=2,
            )

        if self._is_torch_mode and prewarm_all_configs is not None and any(bool(g.get("prewarm_jit", True)) for g in self.param_groups):
            prewarm_all_configs(self)

    @property
    def last_backend(self) -> Optional[str]:
        """Return the backend name that executed the most recent step."""
        return self._last_backend

    @property
    def resolved_execution(self) -> Optional[str]:
        """Return the benchmark-selected concrete backend when `execution='auto'` is active."""
        if self._resolved_auto_exec:
            return next(reversed(self._resolved_auto_exec.values()))
        if self._tuned_auto_exec is not None:
            return self._tuned_auto_exec
        return self.tuning_info.get("resolved_execution") if isinstance(self.tuning_info, dict) else None

    @classmethod
    def probe_backends(cls, *, force: bool = False) -> Dict[str, Dict[str, Any]]:
        """Run live micro-probes across all optimizer and data backends."""
        return probe_all_backends(force=force)

    @classmethod
    def benchmark_backends(cls, params: Any, *, steps: int = 7, measure_last: int = 2, max_memory_mb: float = 128.0, use_cache: bool = False, **optimizer_kwargs: Any) -> Dict[str, Any]:
        """Benchmark healthy candidate backends over `steps` steps, timing only the last `measure_last` steps."""
        return _benchmark_backends(params, steps=steps, measure_last=measure_last, max_memory_mb=max_memory_mb, use_cache=use_cache, **optimizer_kwargs)

    @classmethod
    def get_math_version(cls) -> str:
        """Return the latest active LuminaV optimizer math version."""
        return cls.MATH_VERSION

    @classmethod
    def help(cls, topic: str = "optimizer", *, output: Optional[Any] = None, print_out: bool = True, include_hardware: bool = True) -> str:
        """Display and optionally save LuminaV optimizer parameter and API documentation."""
        from ..cli import help as _lm_help
        return _lm_help(topic=topic, output=output, print_out=print_out, include_hardware=include_hardware)

    def __getattr__(self, name: str) -> Any:
        msg = removed_attr_message(name)
        if msg is not None:
            raise AttributeError(msg)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        for name, default in self.defaults.items():
            param_group.setdefault(name, default)
        validate_and_normalize_group(param_group)
        validate_fp16_fused_fields(param_group)
        raw_p = param_group["params"]
        is_single = (HAS_TORCH and torch is not None and isinstance(raw_p, torch.Tensor)) or not hasattr(raw_p, "__iter__")
        seen_ids: set[int] = set()
        param_group["params"] = [
            p for p in ([raw_p] if is_single else raw_p) if not (id(p) in seen_ids or seen_ids.add(id(p)))  # type: ignore[func-returns-value]
        ]
        if not getattr(self, "_is_torch_mode", False):
            if any(id(p) in {id(x) for g in self.param_groups for x in g["params"]} for p in param_group["params"]):
                raise ValueError("some parameters appear in more than one parameter group")
            self.param_groups.append(param_group)
            return
        super().add_param_group(param_group)
        if hasattr(self, "_fused_buckets"):
            if bool(param_group.get("fuse_tensors", False)):
                self.fuse_tensors = True
                build_contiguous_buckets(self)
            if bool(param_group.get("prewarm_jit", True)) and prewarm_all_configs is not None:
                prewarm_all_configs(self)

    def attach_in_backward(
        self, *, clear_grad: bool = True, enabled: bool = True,
        pre_resolve_execution: bool = True, warn: bool = True,
    ) -> InBackwardController:
        """Attach in-backward stepping hooks so each parameter updates during backward."""
        from .in_backward import attach_in_backward as _attach_in_backward
        return _attach_in_backward(
            self, clear_grad=clear_grad, enabled=enabled,
            pre_resolve_execution=pre_resolve_execution, warn=warn,
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        if not getattr(self, "_is_torch_mode", False):
            for group in self.param_groups:
                for p in group["params"]:
                    if hasattr(p, "grad") and p.grad is not None:
                        if set_to_none:
                            p.grad = None
                        elif hasattr(p.grad, "zero_"):
                            p.grad.zero_()
                        elif hasattr(p.grad, "fill"):
                            p.grad.fill(0)
            return
        if HAS_TORCH and torch is not None and hasattr(super(), "zero_grad"):
            super().zero_grad(set_to_none=set_to_none)

    @staticmethod
    def detect_hardware() -> Dict[str, Any]:
        """Query active CPU SIMD ISA, CubeCL GPU device, and Triton AOT/JIT capabilities."""
        if _luminamoon_rs is not None:
            info = _luminamoon_rs.detect_hardware_pyo3()
        else:
            info = {
                "simd_backend": "PyTorch Universal Fallback", "triton_aot_available": False,
                "triton_arch": None, "cubecl_available": False, "cubecl_backend": None,
                "gpu_device_name": None, "wave32_supported": False,
                "gpu_dispatch_threshold": _c.DEFAULT_GPU_DISPATCH_THRESHOLD,
            }
        if info.get("gpu_device_name") is None and HAS_TORCH and torch is not None and torch.cuda.is_available():
            try:
                info["gpu_device_name"] = str(torch.cuda.get_device_name(0))
            except Exception:
                pass
        return info

    def state_dict(self, *, to_cpu: bool = False) -> Dict[str, Any]:
        return export_state_dict(self, super().state_dict, to_cpu=to_cpu)

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        import_state_dict(self, state_dict, super().load_state_dict)
        for group in self.param_groups:
            validate_fp16_fused_fields(group)
        if not getattr(self, "_is_torch_mode", False):
            return
        self.fuse_tensors = any(bool(g.get("fuse_tensors", False)) for g in self.param_groups)
        self.prewarm_jit = any(bool(g.get("prewarm_jit", True)) for g in self.param_groups)
        if self.fuse_tensors:
            sync_or_rebuild_fused_buckets(self)
        else:
            self._fused_buckets.clear()
        if self.prewarm_jit and prewarm_all_configs is not None:
            prewarm_all_configs(self)

    def _dispatch_cpu_batch(
        self, group: Dict[str, Any], params: list[Any], grads: list[Any], exp_avgs: list[Any],
        exp_avg_sqs: list[Any], master_params: list[Any], scratches: list[Any],
        steps: list[int], param_indices: List[int],
    ) -> None:
        dispatch_cpu_batch(
            self, group, params, grads, exp_avgs, exp_avg_sqs, master_params, scratches,
            steps, param_indices, rs_ext=_luminamoon_rs, build_rust_config_fn=build_rust_config,
            step_gpu_group_fn=step_gpu_group, step_numpy_group_fn=step_numpy_group, logger=logger,
        )

    @_no_grad_decorator
    def step(self, closure: Optional[Callable[[], float]] = None, grads: Optional[Any] = None, *, grad_scale: Optional[Union[float, int, Any]] = None) -> Optional[float]:
        """Perform a single optimization step across all parameter groups."""
        loss = None
        if closure is not None:
            if HAS_TORCH and torch is not None and hasattr(torch, "enable_grad"):
                with torch.enable_grad(): loss = closure()
            else:
                loss = closure()
        needs_fused = grad_scale is not None or (self._is_torch_mode and any(g.get("fp16_b_safe_ratio") is not None or g.get("cautious_ema_beta") is not None for g in self.param_groups))
        if needs_fused:
            step_luminav_with_grad_scale(self, grad_scale=1.0 if grad_scale is None else grad_scale, grads=grads, standard_step_fn=self._step_standard)
            return loss
        self._step_standard(grads=grads)
        return loss

    def _step_standard(self, grads: Optional[Any] = None) -> None:
        ctrl = getattr(self, "_in_backward_controller", None)
        if ctrl is not None and grads is None and hasattr(ctrl, "warn_if_double_step"):
            ctrl.warn_if_double_step(self.param_groups)

        group_param_offset = 0
        for group in self.param_groups:
            if group.get("_validated_sig") != compute_group_sig(group):
                validate_and_normalize_group(group)

            group_params = group["params"]
            raw_grads: List[Any] = []
            for idx, p in enumerate(group_params):
                g = grads[group_param_offset + idx] if (isinstance(grads, (list, tuple)) and group_param_offset + idx < len(grads)) else None
                if g is None and isinstance(grads, dict):
                    try:
                        g = grads.get(p)
                    except TypeError:
                        g = grads.get(id(p))
                raw_grads.append(getattr(p, "grad", None) if g is None else g)
            has_active_grad = any(g is not None for g in raw_grads)
            # Resolve execution='auto' locally without hidden global collectives so rank-local
            # optimizers and asymmetric shard/pipeline groups cannot deadlock or corrupt NCCL.
            self._active_auto_exec = resolve_auto_execution(self, group) if has_active_grad else None
            try:
                buf_count, fsdp_sync = group["buffer"], bool(group["fsdp_sync"])
                if (
                    self._is_torch_mode and bool(group.get("fuse_tensors", False)) and not fsdp_sync
                    and step_gpu_group is not None
                    and step_fused_buckets(self, group, grads, _luminamoon_rs, step_gpu_group, group_param_offset=group_param_offset)
                ):
                    group_param_offset += len(group_params)
                    continue

                cpu_batch: List[Tuple[Any, Any, Any, Any, Any, Any, int, int]] = []
                gpu_batch: List[Tuple[Any, Any, Any, Any, Any, Any, int, int]] = []
                cpu_steps: List[Tuple[Dict[str, Any], int]] = []
                gpu_steps: List[Tuple[Dict[str, Any], int]] = []
                global_active: Optional[List[bool]] = None
                global_steps: Optional[List[int]] = None
                if self._is_torch_mode and fsdp_sync and group_params and HAS_TORCH and torch is not None:
                    from .backends.fsdp import sync_fsdp_grad_presence, warn_plain_tensor_fsdp_sync
                    warn_plain_tensor_fsdp_sync(self, group_params)
                    global_active, global_steps = sync_fsdp_grad_presence(
                        self.state, group, group_params, raw_grads, fallback_seed=getattr(self, "seed", 1337)
                    )

                for idx, (p, g) in enumerate(zip(group_params, raw_grads)):
                    global_grad_idx = group_param_offset + idx
                    if g is None:
                        if global_active is None or not global_active[idx]:
                            continue
                        _validate_supported_dtype(p, "param")
                        if not (HAS_TORCH and torch is not None and isinstance(p, torch.Tensor)):
                            continue
                        state = ensure_param_state(self, p, p, group, True)
                        step_val = global_steps[idx] if global_steps is not None else 1
                        sq = state.get("exp_avg_sq") if is_dual_buffer(buf_count) else None
                        gpu_batch.append((p, None, state["exp_avg"], sq, state.get("master_param"), state["scratch"], step_val, global_grad_idx))
                        continue
                    if getattr(g, "is_sparse", False):
                        raise RuntimeError("LuminaV does not support sparse gradients.")
                    _validate_supported_dtype(p, "param")
                    _validate_supported_dtype(g, "grad")
                    is_torch_tensor = HAS_TORCH and torch is not None and isinstance(p, torch.Tensor)
                    is_dt = is_torch_tensor and hasattr(p, "to_local") and hasattr(p, "device_mesh") and hasattr(p, "placements")
                    p_numel = getattr(p, "to_local")().numel() if is_dt else _numel(p)
                    g_numel = getattr(g, "to_local")().numel() if (is_dt and hasattr(g, "to_local")) else _numel(g)
                    if g_numel != p_numel:
                        raise ValueError(f"Gradient numel ({g_numel}) does not match parameter {idx} numel ({p_numel}).")
                    if p_numel == 0 and not fsdp_sync:
                        continue
                    if not is_dt and not _is_contiguous(g):
                        g = _make_contiguous(g)
                    dev_type = p.device.type if (is_torch_tensor and hasattr(p, "device")) else "cpu"
                    eff_exec = self._active_auto_exec or str(group.get("execution", "auto"))
                    use_gpu_path = (dev_type != "cpu") or (is_torch_tensor and (fsdp_sync or is_dt or (eff_exec == "eager" and not p.is_contiguous())))
                    if not use_gpu_path and hasattr(p, "is_contiguous") and not p.is_contiguous():
                        raise ValueError(f"LuminaV requires contiguous parameters for native zero-copy execution. Call .contiguous() on parameter {idx}.")
                    if not use_gpu_path and hasattr(p, "flags") and not getattr(getattr(p, "flags", None), "c_contiguous", True):
                        raise ValueError(f"LuminaV requires contiguous parameters for native zero-copy execution. Call np.ascontiguousarray() on parameter {idx}.")
                    state = ensure_param_state(self, p, p, group, is_torch_tensor)
                    curr_step = state["step"]
                    local_step_val = (int(curr_step.item()) if hasattr(curr_step, "item") else int(curr_step)) + 1
                    step_val = global_steps[idx] if global_steps is not None else local_step_val
                    sq = state.get("exp_avg_sq") if is_dual_buffer(buf_count) else None
                    entry = (p, g, state["exp_avg"], sq, state.get("master_param"), state["scratch"], step_val, global_grad_idx)
                    (gpu_batch if use_gpu_path else cpu_batch).append(entry)
                    (gpu_steps if use_gpu_path else cpu_steps).append((state, step_val))
                if cpu_batch:
                    p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, idx_l = map(list, zip(*cpu_batch))
                    self._dispatch_cpu_batch(group, p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, idx_l)
                    for st_d, st_v in cpu_steps: st_d["step"] = st_v
                if gpu_batch and step_gpu_group is not None:
                    p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, idx_l = map(list, zip(*gpu_batch))
                    step_gpu_group(self, group, p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, orig_indices=idx_l)
                    for st_d, st_v in gpu_steps: st_d["step"] = st_v
                group_param_offset += len(group["params"])
            finally:
                self._active_auto_exec = None
