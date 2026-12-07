from __future__ import annotations

from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import torch

from ...optimizer.autotune import _UNSET, _UnsetType
from ...optimizer.backends import step_gpu_group
from ...optimizer.backends.fsdp import sync_fsdp_grad_presence, warn_plain_tensor_fsdp_sync
from ...optimizer.config import compute_group_sig, is_dual_buffer, validate_and_normalize_group
from ...optimizer.luminav import LuminaV
from ...optimizer.state import ensure_param_state
from ...optimizer.validation import _is_contiguous, _make_contiguous, _numel, _validate_supported_dtype
from .._warnings import warn_experimental
from ._cautious_step import step_momentum_only_batch
from ._cautious_triton import is_triton_momentum_only_available

CautiousMode = Literal["momentum_only", "legacy", "off"]
VALID_CAUTIOUS_MODES: Tuple[CautiousMode, ...] = ("momentum_only", "legacy", "off")


def _normalize_cautious_mode(value: Any) -> CautiousMode:
    if not isinstance(value, str):
        raise ValueError(f"Invalid cautious_mode: {value!r}. Expected one of {VALID_CAUTIOUS_MODES}.")
    lower = value.strip().lower()
    if lower in VALID_CAUTIOUS_MODES:
        return lower  # type: ignore[return-value]
    raise ValueError(f"Invalid cautious_mode: {value!r}. Expected one of {VALID_CAUTIOUS_MODES}.")


class LuminaVCautiousExperimental(LuminaV):
    """Experimental LuminaV subclass for momentum-only cautious masking.

    Subclasses ``LuminaV`` to reuse its validation, defaults,
    ``state_dict`` / ``load_state_dict`` (6-slot ``scratch`` and FP16 ``bf16_bits``),
    ``momentum_type="rpm"``, ``variance_type="rtv"``, ``fsdp_sync`` / ``DTensor``
    handling, and CPU ``in_backward`` hooks. Only ``cautious_mode="momentum_only"``
    changes the cautious masking formula (Liang et al., ICLR 2026, Eq. 5);
    ``"legacy"`` and ``"off"`` delegate to ``LuminaV``.
    """

    def __init__(
        self,
        params: Any,
        *args: Any,
        cautious_mode: Union[CautiousMode, _UnsetType] = _UNSET,
        cautious: Union[bool, _UnsetType] = _UNSET,
        warn: bool = True,
        **kwargs: Any,
    ) -> None:
        warn_experimental(
            "luminamoon.experimental.optimizer.LuminaVCautiousExperimental",
            warn=warn,
            stacklevel=3,
        )
        if cautious is not _UNSET and not isinstance(cautious, bool):
            raise ValueError(f"cautious must be a bool, got {cautious!r}.")
        if cautious_mode is _UNSET:
            mode: CautiousMode = "off" if cautious is False else "momentum_only"
        else:
            mode = _normalize_cautious_mode(cautious_mode)
            if cautious is not _UNSET and cautious != (mode != "off"):
                raise ValueError(
                    f"Conflicting cautious={cautious!r} and cautious_mode={mode!r}. "
                    "Use cautious_mode='off' when cautious=False."
                )
        self._default_cautious_mode: CautiousMode = mode
        super().__init__(params, *args, cautious=(mode != "off"), **kwargs)
        self.defaults["cautious_mode"] = mode

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        raw_mode = param_group.get("cautious_mode")
        raw_cautious = param_group.get("cautious")
        if raw_mode is None:
            mode: CautiousMode = (
                "off"
                if raw_cautious is False
                else getattr(self, "_default_cautious_mode", "momentum_only")
            )
        else:
            mode = _normalize_cautious_mode(raw_mode)
            if raw_cautious is not None and bool(raw_cautious) != (mode != "off"):
                raise ValueError(
                    f"Conflicting cautious={raw_cautious!r} and cautious_mode={mode!r} in param group."
                )
        param_group["cautious_mode"] = mode
        param_group["cautious"] = mode != "off"
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            if "cautious_mode" not in group:
                fallback = getattr(self, "_default_cautious_mode", "momentum_only")
                group["cautious_mode"] = fallback if bool(group.get("cautious", True)) else "off"
            else:
                group["cautious_mode"] = _normalize_cautious_mode(group["cautious_mode"])
                group["cautious"] = group["cautious_mode"] != "off"

    def attach_in_backward(
        self,
        *,
        clear_grad: bool = True,
        enabled: bool = True,
        pre_resolve_execution: bool = True,
        warn: bool = True,
    ) -> Any:
        for group in self.param_groups:
            if _normalize_cautious_mode(group.get("cautious_mode", "momentum_only")) != "momentum_only":
                continue
            if bool(group.get("fsdp_sync", False)):
                raise NotImplementedError(
                    "LuminaVCautiousExperimental(cautious_mode='momentum_only') does not yet support "
                    "attach_in_backward with fsdp_sync=True."
                )
            for p in group["params"]:
                is_dt = hasattr(p, "to_local") and hasattr(p, "device_mesh") and hasattr(p, "placements")
                if is_dt or (hasattr(p, "device") and p.device.type != "cpu"):
                    raise NotImplementedError(
                        "LuminaVCautiousExperimental(cautious_mode='momentum_only') supports "
                        "attach_in_backward on CPU tensors; use standard step() for GPU or DTensor."
                    )
        return super().attach_in_backward(
            clear_grad=clear_grad,
            enabled=enabled,
            pre_resolve_execution=pre_resolve_execution,
            warn=warn,
        )

    def _dispatch_cpu_batch(
        self,
        group: Dict[str, Any],
        params: List[Any],
        grads: List[Any],
        exp_avgs: List[Any],
        exp_avg_sqs: List[Any],
        master_params: List[Any],
        scratches: List[Any],
        steps: List[Any],
        param_indices: List[int],
    ) -> None:
        if _normalize_cautious_mode(group.get("cautious_mode", "momentum_only")) == "momentum_only":
            if not self._is_torch_mode:
                raise NotImplementedError("cautious_mode='momentum_only' requires PyTorch tensors.")
            self._last_backend = step_momentum_only_batch(
                group, params, grads, exp_avgs, exp_avg_sqs, master_params, scratches, steps, param_indices,
                fallback_seed=getattr(self, "seed", 1337),
                allow_collectives=not getattr(self, "_in_backward_no_collectives", False),
            )
            return
        super()._dispatch_cpu_batch(
            group, params, grads, exp_avgs, exp_avg_sqs, master_params, scratches, steps, param_indices
        )

    @torch.no_grad()
    def step(
        self,
        closure: Optional[Callable[[], Any]] = None,
        grads: Optional[Any] = None,
    ) -> Any:
        for group in self.param_groups:
            mode = _normalize_cautious_mode(group.get("cautious_mode", "momentum_only"))
            group["cautious_mode"] = mode
            group["cautious"] = mode != "off"

        if all(g["cautious_mode"] != "momentum_only" for g in self.param_groups):
            return super().step(closure=closure, grads=grads)

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        ctrl = getattr(self, "_in_backward_controller", None)
        if ctrl is not None and grads is None and hasattr(ctrl, "warn_if_double_step"):
            ctrl.warn_if_double_step(self.param_groups)

        group_offset = 0
        for group in self.param_groups:
            n_params = len(group["params"])
            if group.get("_validated_sig") != compute_group_sig(group):
                validate_and_normalize_group(group)

            is_mom_only = group["cautious_mode"] == "momentum_only"
            if is_mom_only and not self._is_torch_mode:
                raise NotImplementedError("cautious_mode='momentum_only' requires PyTorch tensors.")

            buf_count, fsdp_sync = group["buffer"], bool(group["fsdp_sync"])
            group_params = group["params"]
            raw_grads: List[Any] = []
            for idx, p in enumerate(group_params):
                g = grads[group_offset + idx] if (isinstance(grads, (list, tuple)) and group_offset + idx < len(grads)) else None
                if g is None and isinstance(grads, dict):
                    try:
                        g = grads.get(p)
                    except TypeError:
                        g = grads.get(id(p))
                raw_grads.append(getattr(p, "grad", None) if g is None else g)

            global_active: Optional[List[bool]] = None
            global_steps: Optional[List[int]] = None
            if fsdp_sync and group_params:
                warn_plain_tensor_fsdp_sync(self, group_params)
                global_active, global_steps = sync_fsdp_grad_presence(
                    self.state, group, group_params, raw_grads, fallback_seed=getattr(self, "seed", 1337)
                )

            cpu_batch: List[Tuple[Any, Any, Any, Any, Any, Any, int, int]] = []
            gpu_batch: List[Tuple[Any, Any, Any, Any, Any, Any, int, int]] = []
            step_updates: List[Tuple[Dict[str, Any], int]] = []
            for idx, (p, g) in enumerate(zip(group_params, raw_grads)):
                global_idx = group_offset + idx
                if g is None:
                    if global_active is None or not global_active[idx]:
                        continue
                    _validate_supported_dtype(p, "param")
                    st = ensure_param_state(self, p, p, group, True)
                    step_val = global_steps[idx] if global_steps is not None else 1
                    sq = st.get("exp_avg_sq") if is_dual_buffer(buf_count) else None
                    gpu_batch.append((p, None, st["exp_avg"], sq, st.get("master_param"), st["scratch"], step_val, global_idx))
                    continue
                if getattr(g, "is_sparse", False):
                    raise RuntimeError("LuminaV does not support sparse gradients.")
                _validate_supported_dtype(p, "param")
                _validate_supported_dtype(g, "grad")
                is_dt = hasattr(p, "to_local") and hasattr(p, "device_mesh") and hasattr(p, "placements")
                p_numel = getattr(p, "to_local")().numel() if is_dt else _numel(p)
                g_numel = getattr(g, "to_local")().numel() if (is_dt and hasattr(g, "to_local")) else _numel(g)
                if g_numel != p_numel:
                    raise ValueError(f"Gradient numel ({g_numel}) does not match parameter {idx} numel ({p_numel}).")
                if p_numel == 0 and not fsdp_sync:
                    continue
                if not is_dt and not _is_contiguous(g):
                    g = _make_contiguous(g)
                st = ensure_param_state(self, p, p, group, True)
                curr_step = st["step"]
                local_step = (int(curr_step.item()) if hasattr(curr_step, "item") else int(curr_step)) + 1
                step_val = global_steps[idx] if global_steps is not None else local_step
                sq = st.get("exp_avg_sq") if is_dual_buffer(buf_count) else None
                entry = (p, g, st["exp_avg"], sq, st.get("master_param"), st["scratch"], step_val, global_idx)
                use_gpu = (
                    is_mom_only or (p.device.type != "cpu") or fsdp_sync or is_dt
                    or (str(group.get("execution", "auto")) == "eager" and not p.is_contiguous())
                )
                (gpu_batch if use_gpu else cpu_batch).append(entry)
                step_updates.append((st, step_val))

            if cpu_batch:
                p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, idx_l = map(list, zip(*cpu_batch))
                super()._dispatch_cpu_batch(group, p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, idx_l)
            if gpu_batch:
                p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, idx_l = map(list, zip(*gpu_batch))
                if is_mom_only:
                    self._last_backend = step_momentum_only_batch(
                        group, p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, idx_l,
                        fallback_seed=getattr(self, "seed", 1337),
                        allow_collectives=not getattr(self, "_in_backward_no_collectives", False),
                    )
                elif step_gpu_group is not None:
                    step_gpu_group(self, group, p_l, g_l, m_l, v_l, mp_l, sc_l, st_l, orig_indices=idx_l)
            for st_d, st_v in step_updates:
                st_d["step"] = st_v
            group_offset += n_params

        return loss


__all__ = [
    "CautiousMode",
    "LuminaVCautiousExperimental",
    "VALID_CAUTIOUS_MODES",
    "is_triton_momentum_only_available",
]
