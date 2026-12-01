from __future__ import annotations

from contextlib import contextmanager
import os
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple
import warnings
import weakref

from .backends import resolve_auto_execution, step_gpu_group
from .config import ExecutionMode, compute_group_sig, is_dual_buffer, validate_and_normalize_group
from .state import ensure_param_state
from .validation import (
    HAS_TORCH,
    _is_contiguous,
    _make_contiguous,
    _numel,
    _validate_supported_dtype,
    torch,
)


def _supports_post_accumulate_grad_hook() -> bool:
    if not (HAS_TORCH and torch is not None):
        return False
    return hasattr(torch.Tensor, "register_post_accumulate_grad_hook")


def _is_deterministic() -> bool:
    if not (HAS_TORCH and torch is not None and hasattr(torch, "are_deterministic_algorithms_enabled")):
        return False
    return bool(torch.are_deterministic_algorithms_enabled())


def _is_distributed_multi_rank() -> bool:
    if not (HAS_TORCH and torch is not None and hasattr(torch, "distributed")):
        return False
    dist = torch.distributed
    return bool(dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)


def _is_dtensor_param(p: Any) -> bool:
    return hasattr(p, "to_local") and hasattr(p, "device_mesh") and hasattr(p, "placements")


_SUPPRESS_VALUES = frozenset({"1", "true", "yes", "on"})


def _warnings_suppressed() -> bool:
    return os.environ.get("LUMINAMOON_SUPPRESS_WARNINGS", "").strip().lower() in _SUPPRESS_VALUES


def _remove_handles(handles: List[Any]) -> None:
    for h in handles:
        h.remove()
    handles.clear()


def _step_single_param(
    opt: Any,
    group: Dict[str, Any],
    p: Any,
    param_idx: int,
    *,
    clear_grad: bool,
    resolved_cache: Dict[int, Tuple[Any, bool, Optional[ExecutionMode]]],
) -> bool:
    """Execute one LuminaV update for a single PyTorch parameter during backward."""
    g = getattr(p, "grad", None)
    if g is None:
        return False
    if getattr(g, "is_sparse", False):
        raise RuntimeError("LuminaV does not support sparse gradients.")

    if group.get("_validated_sig") != compute_group_sig(group):
        validate_and_normalize_group(group)

    _validate_supported_dtype(p, "param")
    _validate_supported_dtype(g, "grad")

    is_dt = _is_dtensor_param(p)
    fsdp_sync = bool(group["fsdp_sync"])
    p_numel = getattr(p, "to_local")().numel() if is_dt else _numel(p)
    if p_numel == 0 and not fsdp_sync:
        if clear_grad:
            p.grad = None
        return False

    if not is_dt and not _is_contiguous(g):
        g = _make_contiguous(g)

    dev_type = p.device.type if hasattr(p, "device") else "cpu"
    use_gpu_path = (dev_type != "cpu") or fsdp_sync or is_dt

    if not use_gpu_path and hasattr(p, "is_contiguous") and not p.is_contiguous():
        raise ValueError(
            f"LuminaV requires contiguous parameters for zero-copy execution. "
            f"Call .contiguous() on parameter {param_idx}."
        )

    exec_for_step: Optional[ExecutionMode] = None
    if str(group.get("execution", "auto")) == "auto":
        cur_sig = group.get("_validated_sig")
        cur_det = _is_deterministic()
        cached = resolved_cache.get(id(group))
        if cached is not None and cached[0] == cur_sig and cached[1] == cur_det:
            exec_for_step = cached[2]
        elif _is_distributed_multi_rank():
            # Never invoke collective broadcast_object_list inside an asynchronous
            # per-parameter backward hook where ranks can have asymmetric active grads.
            exec_for_step = "eager" if cur_det else None
            resolved_cache[id(group)] = (cur_sig, cur_det, exec_for_step)
        else:
            exec_for_step = resolve_auto_execution(opt, group)
            resolved_cache[id(group)] = (cur_sig, cur_det, exec_for_step)

    prev_auto_exec = getattr(opt, "_active_auto_exec", None)
    opt._active_auto_exec = exec_for_step
    try:
        state = ensure_param_state(opt, p, p, group, True)
        prev_step = state["step"]
        step_val = (int(prev_step.item()) if hasattr(prev_step, "item") else int(prev_step)) + 1
        state["step"] = step_val
        try:
            sq = state.get("exp_avg_sq") if is_dual_buffer(group["buffer"]) else None
            if not use_gpu_path:
                opt._dispatch_cpu_batch(
                    group,
                    [p],
                    [g],
                    [state["exp_avg"]],
                    [sq],
                    [state.get("master_param")],
                    [state["scratch"]],
                    [step_val],
                    [param_idx],
                )
            elif step_gpu_group is not None:
                step_gpu_group(
                    opt,
                    group,
                    [p],
                    [g],
                    [state["exp_avg"]],
                    [sq],
                    [state.get("master_param")],
                    [state["scratch"]],
                    [step_val],
                    orig_indices=[param_idx],
                )
            else:
                raise RuntimeError("LuminaV GPU/PyTorch step backend is unavailable.")
        except Exception:
            state["step"] = prev_step
            raise
    finally:
        opt._active_auto_exec = prev_auto_exec

    if clear_grad:
        p.grad = None
    return True


class InBackwardController:
    """Controller that steps each LuminaV parameter as its gradient finishes in backward.

    Uses ``torch.Tensor.register_post_accumulate_grad_hook`` (PyTorch >= 2.1) to apply
    the per-parameter LuminaV update immediately after gradient accumulation and, when
    ``clear_grad=True``, release ``param.grad`` before earlier layers complete backward.
    Preserves each parameter's original group index so stochastic rounding matches
    ``LuminaV.step()``.

    Note: Global gradient norm clipping (``clip_grad_norm_``) requires all parameter
    gradients at once and does not pair with ``clear_grad=True`` in-backward stepping.
    Use LuminaV's per-parameter ``bound=True``, ``cautious=True``, or
    ``variance_type="rtv"`` instead.
    """

    def __init__(
        self,
        optimizer: Any,
        *,
        clear_grad: bool = True,
        enabled: bool = True,
        pre_resolve_execution: bool = True,
        warn: bool = True,
    ) -> None:
        if not getattr(optimizer, "_is_torch_mode", False):
            raise RuntimeError("LuminaV in-backward stepping requires PyTorch parameters with autograd support.")
        if not _supports_post_accumulate_grad_hook():
            raise RuntimeError(
                "LuminaV in-backward stepping requires PyTorch >= 2.1 "
                "(Tensor.register_post_accumulate_grad_hook)."
            )

        # Keep a one-way optimizer -> controller strong reference so dropping the
        # optimizer releases hooks deterministically without waiting for cyclic GC.
        self._optimizer_ref: weakref.ReferenceType[Any] = weakref.ref(optimizer)
        self._clear_grad = bool(clear_grad)
        self._enabled = bool(enabled)
        self._pre_resolve_execution = bool(pre_resolve_execution)
        self._warn = bool(warn)
        self._warned_clip_grad = False
        self._warned_ddp = False
        self._lock = threading.RLock()
        self._handles: List[Any] = []
        self._finalizer: Optional[weakref.finalize] = None
        self._attached = False
        self._stepped_in_pass = 0
        self._total_param_steps = 0
        self._resolved_group_exec: Dict[int, Tuple[Any, bool, Optional[ExecutionMode]]] = {}
        self.attach()

    def _require_optimizer(self) -> Any:
        opt = self._optimizer_ref()
        if opt is None:
            raise RuntimeError("Target LuminaV optimizer has already been garbage-collected.")
        return opt

    @property
    def attached(self) -> bool:
        return self._attached

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        with self._lock:
            self._enabled = bool(value)

    @property
    def clear_grad(self) -> bool:
        return self._clear_grad

    @clear_grad.setter
    def clear_grad(self, value: bool) -> None:
        with self._lock:
            self._clear_grad = bool(value)

    @property
    def warn(self) -> bool:
        return self._warn

    @warn.setter
    def warn(self, value: bool) -> None:
        with self._lock:
            self._warn = bool(value)

    @property
    def num_hooks(self) -> int:
        with self._lock:
            return len(self._handles)

    @property
    def stepped_in_pass(self) -> int:
        with self._lock:
            return self._stepped_in_pass

    @property
    def total_param_steps(self) -> int:
        with self._lock:
            return self._total_param_steps

    def attach(self) -> InBackwardController:
        """Register post-accumulate-grad hooks for all trainable leaf parameters."""
        with self._lock:
            if self._attached:
                return self

            opt = self._require_optimizer()
            existing = getattr(opt, "_in_backward_controller", None)
            if existing is not None and existing is not self and getattr(existing, "attached", False):
                raise RuntimeError(
                    "An active InBackwardController is already attached to this LuminaV optimizer. "
                    "Call detach() on the existing controller before attaching a new one."
                )

            self._resolved_group_exec.clear()
            seen_ids: set[int] = set()
            handles: List[Any] = []
            ctrl_ref = weakref.ref(self)
            opt_ref = self._optimizer_ref
            cur_det = _is_deterministic()
            is_dist_auto = _is_distributed_multi_rank()

            try:
                group_param_offset = 0
                has_non_dtensor = False
                for group in opt.param_groups:
                    if group.get("_validated_sig") != compute_group_sig(group):
                        validate_and_normalize_group(group)

                    if self._pre_resolve_execution and str(group.get("execution", "auto")) == "auto":
                        has_trainable = any(
                            isinstance(p, torch.Tensor) and p.requires_grad and p.is_leaf
                            for p in group.get("params", [])
                        )
                        if has_trainable or is_dist_auto:
                            resolved = resolve_auto_execution(opt, group)
                            self._resolved_group_exec[id(group)] = (group.get("_validated_sig"), cur_det, resolved)

                    for param_idx, p in enumerate(group.get("params", [])):
                        if not isinstance(p, torch.Tensor) or not p.requires_grad or not p.is_leaf:
                            continue
                        pid = id(p)
                        if pid in seen_ids:
                            continue
                        seen_ids.add(pid)
                        if not _is_dtensor_param(p):
                            has_non_dtensor = True
                        global_param_idx = group_param_offset + param_idx

                        def _make_hook(grp_id: int, p_idx: int) -> Any:
                            def _post_accum_hook(tensor: Any) -> None:
                                ctrl = ctrl_ref()
                                cur_opt = opt_ref()
                                if ctrl is None or cur_opt is None:
                                    return
                                with ctrl._lock:
                                    if not ctrl._attached or not ctrl._enabled:
                                        return
                                    grp = next((g for g in cur_opt.param_groups if id(g) == grp_id), None)
                                    if grp is None:
                                        grp = next(
                                            (g for g in cur_opt.param_groups if any(q is tensor for q in g.get("params", []))),
                                            None,
                                        )
                                    if grp is None:
                                        return
                                    with torch.no_grad():
                                        stepped = _step_single_param(
                                            cur_opt,
                                            grp,
                                            tensor,
                                            p_idx,
                                            clear_grad=ctrl._clear_grad,
                                            resolved_cache=ctrl._resolved_group_exec,
                                        )
                                    if stepped:
                                        ctrl._stepped_in_pass += 1
                                        ctrl._total_param_steps += 1

                            return _post_accum_hook

                        handles.append(p.register_post_accumulate_grad_hook(_make_hook(id(group), global_param_idx)))
                    group_param_offset += len(group.get("params", []))
            except Exception:
                _remove_handles(handles)
                self._resolved_group_exec.clear()
                raise

            self._handles = handles
            self._finalizer = weakref.finalize(self, _remove_handles, handles)
            self._attached = True
            opt._in_backward_controller = self
            if self._warn and not self._warned_clip_grad and not _warnings_suppressed():
                self._warned_clip_grad = True
                warnings.warn(
                    "LuminaV is designed without global clip_grad_norm_. "
                    "While in-backward stepping is active, calling clip_grad_norm_ after backward() "
                    "observes cleared (clear_grad=True) or already-applied (clear_grad=False) gradients; "
                    "use per-parameter bound=True, cautious=True, or variance_type='rtv' instead. "
                    "Pass warn=False or set LUMINAMOON_SUPPRESS_WARNINGS=1 to suppress.",
                    UserWarning,
                    stacklevel=3,
                )
            if (
                self._warn
                and not self._warned_ddp
                and not _warnings_suppressed()
                and is_dist_auto
                and has_non_dtensor
                and not any(bool(g.get("fsdp_sync", False)) for g in opt.param_groups)
            ):
                self._warned_ddp = True
                warnings.warn(
                    "LuminaV in-backward stepping is attached in a multi-rank process group "
                    "with non-DTensor parameters (such as DistributedDataParallel). "
                    "PyTorch DDP reduces gradient buckets asynchronously after post-accumulate-grad "
                    "hooks run, so in-backward stepping can update weights from unsynchronized local "
                    "gradients and leave ranks diverged. Use standard optimizer.step() after backward() "
                    "with DDP, or pair attach_in_backward() with single-GPU or FSDP2 training. "
                    "Pass warn=False or set LUMINAMOON_SUPPRESS_WARNINGS=1 to suppress.",
                    UserWarning,
                    stacklevel=3,
                )
            return self

    def detach(self) -> None:
        """Remove all registered backward hooks from the optimizer's parameters."""
        with self._lock:
            finalizer = self._finalizer
            self._finalizer = None
            if finalizer is not None:
                finalizer.detach()
            _remove_handles(self._handles)
            self._resolved_group_exec.clear()
            self._attached = False

            opt = self._optimizer_ref()
            if opt is not None and getattr(opt, "_in_backward_controller", None) is self:
                opt._in_backward_controller = None

    def refresh(self) -> InBackwardController:
        """Re-register hooks after adding parameter groups or toggling requires_grad."""
        with self._lock:
            self.detach()
            return self.attach()

    def finish_step(self) -> int:
        """Mark the current backward pass complete and advance optimizer._step_count."""
        with self._lock:
            stepped, self._stepped_in_pass = self._stepped_in_pass, 0
            opt = self._optimizer_ref()
            if stepped > 0 and opt is not None:
                opt._step_count = int(getattr(opt, "_step_count", 0)) + 1
                opt._opt_called = True
            return stepped

    @contextmanager
    def accumulate(self) -> Iterator[None]:
        """Pause in-backward stepping inside this block for gradient accumulation micro-batches."""
        with self._lock:
            prev, self._enabled = self._enabled, False
        try:
            yield
        finally:
            with self._lock:
                self._enabled = prev

    def reset_pass(self) -> int:
        """Discard the in-progress backward step counter (e.g. after an aborted backward pass)."""
        with self._lock:
            discarded, self._stepped_in_pass = self._stepped_in_pass, 0
            return discarded

    def __enter__(self) -> InBackwardController:
        if not self._attached:
            self.attach()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None and self.stepped_in_pass > 0:
                self.finish_step()
            elif exc_type is not None:
                self.reset_pass()
        finally:
            self.detach()

    def warn_if_double_step(self, param_groups: List[Dict[str, Any]]) -> None:
        if not (self._attached and self._stepped_in_pass > 0 and self._warn and not _warnings_suppressed()):
            return
        if any(getattr(p, "grad", None) is not None for g in param_groups for p in g["params"]):
            warnings.warn(
                "LuminaV.step() was called after in-backward stepping already updated parameters "
                "with clear_grad=False; this applies a second step with the same gradients. "
                "Call controller.finish_step() instead of optimizer.step().",
                UserWarning, stacklevel=3,
            )


def attach_in_backward(
    optimizer: Any, *, clear_grad: bool = True, enabled: bool = True,
    pre_resolve_execution: bool = True, warn: bool = True,
) -> InBackwardController:
    """Attach in-backward parameter stepping to a PyTorch LuminaV optimizer."""
    return InBackwardController(optimizer, clear_grad=clear_grad, enabled=enabled, pre_resolve_execution=pre_resolve_execution, warn=warn)


__all__ = ["InBackwardController", "attach_in_backward"]
