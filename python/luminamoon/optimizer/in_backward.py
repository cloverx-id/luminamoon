from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple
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
    pre_resolved: Optional[Tuple[Any, Optional[ExecutionMode]]],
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

    is_dt = hasattr(p, "to_local") and hasattr(p, "device_mesh") and hasattr(p, "placements")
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
        exec_for_step = resolve_auto_execution(opt, group)
        if exec_for_step is None and pre_resolved is not None:
            cached_sig, cached_exec = pre_resolved
            if cached_sig == group.get("_validated_sig"):
                exec_for_step = cached_exec

    prev_auto_exec = getattr(opt, "_active_auto_exec", None)
    opt._active_auto_exec = exec_for_step
    try:
        state = ensure_param_state(opt, p, p, group, True)
        curr_step = state["step"]
        step_val = (int(curr_step.item()) if hasattr(curr_step, "item") else int(curr_step)) + 1
        state["step"] = step_val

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
    ) -> None:
        if not getattr(optimizer, "_is_torch_mode", False):
            raise RuntimeError("LuminaV in-backward stepping requires PyTorch parameters with autograd support.")
        if not _supports_post_accumulate_grad_hook():
            raise RuntimeError(
                "LuminaV in-backward stepping requires PyTorch >= 2.1 "
                "(Tensor.register_post_accumulate_grad_hook)."
            )

        self._optimizer = optimizer
        self._clear_grad = bool(clear_grad)
        self._enabled = bool(enabled)
        self._pre_resolve_execution = bool(pre_resolve_execution)
        self._lock = threading.RLock()
        self._handles: List[Any] = []
        self._finalizer: Optional[weakref.finalize] = None
        self._attached = False
        self._stepped_in_pass = 0
        self._total_param_steps = 0
        self._resolved_group_exec: Dict[int, Tuple[Any, Optional[ExecutionMode]]] = {}
        self.attach()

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

            existing = getattr(self._optimizer, "_in_backward_controller", None)
            if existing is not None and existing is not self and getattr(existing, "attached", False):
                raise RuntimeError(
                    "An active InBackwardController is already attached to this LuminaV optimizer. "
                    "Call detach() on the existing controller before attaching a new one."
                )

            self._resolved_group_exec.clear()
            seen_ids: set[int] = set()
            handles: List[Any] = []
            ctrl_ref = weakref.ref(self)
            opt_ref = weakref.ref(self._optimizer)

            try:
                for group_idx, group in enumerate(self._optimizer.param_groups):
                    if group.get("_validated_sig") != compute_group_sig(group):
                        validate_and_normalize_group(group)

                    resolved: Optional[ExecutionMode] = None
                    if self._pre_resolve_execution and str(group.get("execution", "auto")) == "auto":
                        has_trainable = any(
                            isinstance(p, torch.Tensor) and p.requires_grad and p.is_leaf
                            for p in group.get("params", [])
                        )
                        is_dist_auto = bool(
                            hasattr(torch, "distributed")
                            and torch.distributed.is_available()
                            and torch.distributed.is_initialized()
                            and torch.distributed.get_world_size() > 1
                        )
                        if has_trainable or is_dist_auto:
                            resolved = resolve_auto_execution(self._optimizer, group)
                    self._resolved_group_exec[group_idx] = (group.get("_validated_sig"), resolved)

                    for param_idx, p in enumerate(group.get("params", [])):
                        if not isinstance(p, torch.Tensor) or not p.requires_grad or not p.is_leaf:
                            continue
                        pid = id(p)
                        if pid in seen_ids:
                            continue
                        seen_ids.add(pid)

                        def _make_hook(g_idx: int, p_idx: int) -> Any:
                            def _post_accum_hook(tensor: Any) -> None:
                                ctrl = ctrl_ref()
                                opt = opt_ref()
                                if ctrl is None or opt is None:
                                    return
                                with ctrl._lock:
                                    if not ctrl._attached or not ctrl._enabled:
                                        return
                                    if g_idx >= len(opt.param_groups):
                                        return
                                    grp = opt.param_groups[g_idx]
                                    with torch.no_grad():
                                        stepped = _step_single_param(
                                            opt,
                                            grp,
                                            tensor,
                                            p_idx,
                                            clear_grad=ctrl._clear_grad,
                                            pre_resolved=ctrl._resolved_group_exec.get(g_idx),
                                        )
                                    if stepped:
                                        ctrl._stepped_in_pass += 1
                                        ctrl._total_param_steps += 1

                            return _post_accum_hook

                        handles.append(p.register_post_accumulate_grad_hook(_make_hook(group_idx, param_idx)))
            except Exception:
                _remove_handles(handles)
                self._resolved_group_exec.clear()
                raise

            self._handles = handles
            self._finalizer = weakref.finalize(self, _remove_handles, handles)
            self._attached = True
            self._optimizer._in_backward_controller = self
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

            if getattr(self._optimizer, "_in_backward_controller", None) is self:
                self._optimizer._in_backward_controller = None

    def refresh(self) -> InBackwardController:
        """Re-register hooks after adding parameter groups or toggling requires_grad."""
        with self._lock:
            self.detach()
            return self.attach()

    def finish_step(self) -> int:
        """Mark the current backward pass complete and advance optimizer._step_count.

        Returns the number of parameters updated since the previous finish_step() call.
        Calling finish_step() before ``scheduler.step()`` keeps PyTorch LR schedulers
        synchronized without requiring a separate ``optimizer.step()`` call.
        """
        with self._lock:
            stepped = self._stepped_in_pass
            self._stepped_in_pass = 0
            if stepped > 0:
                self._optimizer._step_count = int(getattr(self._optimizer, "_step_count", 0)) + 1
                self._optimizer._opt_called = True
            return stepped

    @contextmanager
    def accumulate(self) -> Iterator[None]:
        """Pause in-backward stepping inside this block for gradient accumulation micro-batches."""
        with self._lock:
            prev = self._enabled
            self._enabled = False
        try:
            yield
        finally:
            with self._lock:
                self._enabled = prev

    def __enter__(self) -> InBackwardController:
        if not self._attached:
            self.attach()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None and self.stepped_in_pass > 0:
                self.finish_step()
        finally:
            self.detach()


def attach_in_backward(
    optimizer: Any,
    *,
    clear_grad: bool = True,
    enabled: bool = True,
    pre_resolve_execution: bool = True,
) -> InBackwardController:
    """Attach in-backward parameter stepping to a PyTorch LuminaV optimizer."""
    return InBackwardController(
        optimizer,
        clear_grad=clear_grad,
        enabled=enabled,
        pre_resolve_execution=pre_resolve_execution,
    )


__all__ = ["InBackwardController", "attach_in_backward"]
