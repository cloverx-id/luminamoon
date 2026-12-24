from __future__ import annotations

from dataclasses import replace
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Set
import warnings

import torch
from torch import Tensor

from ..config import StepOptions
from .eager import step_eager_group
from .fsdp import prepare_fsdp_local_views
from .probe import backend_unavailable_message, probe_triton_runtime
from .triton import HAS_TRITON, dispatch_triton_group

logger = logging.getLogger("LuminaV.GPU")
_SUPPRESS_WARN_VALUES = frozenset({"1", "true", "yes", "on"})


def _triton_install_hint() -> str:
    return "pip install triton-windows" if sys.platform == "win32" else "pip install triton"


def _warn_gpu_triton_fallback(
    opt: Any,
    reason: str,
    *,
    include_install_hint: bool = False,
) -> None:
    """Emit a one-time warning when GPU execution='auto' falls back to slower PyTorch eager."""
    if getattr(opt, "_warned_triton_fallback", False):
        return
    if os.environ.get("LUMINAMOON_SUPPRESS_WARNINGS", "").strip().lower() in _SUPPRESS_WARN_VALUES:
        return
    opt._warned_triton_fallback = True
    if include_install_hint:
        msg = (
            f"LuminaV: {reason}, so execution='auto' on GPU tensors is falling back to the slower "
            f"PyTorch 'eager' backend. Install Triton ({_triton_install_hint()}) for fused GPU kernels, "
            "or pass execution='eager' or set LUMINAMOON_SUPPRESS_WARNINGS=1 to silence this warning."
        )
    else:
        msg = (
            f"LuminaV: {reason}; routing execution='auto' on GPU tensors to the slower PyTorch 'eager' "
            "backend. Pass execution='eager' or set LUMINAMOON_SUPPRESS_WARNINGS=1 to silence this warning."
        )
    warnings.warn(msg, UserWarning, stacklevel=4)


def step_gpu_group(
    opt: Any,
    group: Dict[str, Any],
    params_with_grad: List[Tensor],
    grads: List[Optional[Tensor]],
    exp_avgs: List[Tensor],
    exp_avg_sqs: List[Optional[Tensor]],
    master_params: List[Optional[Tensor]],
    scratches: List[Tensor],
    steps: List[Any],
    orig_indices: Optional[List[int]] = None,
) -> None:
    if not params_with_grad:
        return

    opts = StepOptions.from_group(group, fallback_seed=getattr(opt, "seed", 1337))
    all_accelerator = all(p.device.type in ("cuda", "xpu") for p in params_with_grad)
    deterministic_mode = (
        torch.are_deterministic_algorithms_enabled()
        if hasattr(torch, "are_deterministic_algorithms_enabled")
        else False
    )

    requested_mode = opts.execution
    active_auto = getattr(opt, "_active_auto_exec", None) if requested_mode == "auto" else None
    exec_mode = requested_mode
    if exec_mode == "auto":
        if active_auto == "eager":
            exec_mode = "eager"
        elif HAS_TRITON and all_accelerator and not deterministic_mode:
            probe_ok, probe_msg = probe_triton_runtime(params_with_grad[0].device)
            if probe_ok:
                exec_mode = "triton"
            else:
                if not getattr(opt, "_warned_triton_failure", False):
                    logger.warning("LuminaV: %s; routing execution='auto' to 'eager'.", probe_msg)
                    opt._warned_triton_failure = True
                _warn_gpu_triton_fallback(opt, probe_msg, include_install_hint=False)
                exec_mode = "eager"
        else:
            if all_accelerator and not HAS_TRITON and not deterministic_mode:
                _warn_gpu_triton_fallback(opt, "Triton is not installed", include_install_hint=True)
            exec_mode = "eager"
    elif exec_mode == "triton":
        if deterministic_mode:
            if not getattr(opt, "_warned_triton_deterministic", False):
                logger.warning(
                    "LuminaV: torch.are_deterministic_algorithms_enabled() is True; "
                    "routing execution='triton' to 'eager' to avoid non-deterministic atomic reductions."
                )
                opt._warned_triton_deterministic = True
            exec_mode = "eager"
        elif not HAS_TRITON:
            raise RuntimeError(backend_unavailable_message("triton", reason="Triton package is not installed"))
        elif not all_accelerator:
            raise RuntimeError(
                backend_unavailable_message(
                    "triton",
                    reason="Triton JIT requires CUDA/XPU tensors (found non-accelerator tensors)",
                )
            )
        else:
            probe_ok, probe_msg = probe_triton_runtime(params_with_grad[0].device)
            if not probe_ok:
                raise RuntimeError(backend_unavailable_message("triton", reason=probe_msg))
    elif exec_mode == "cubecl":
        raise RuntimeError(
            backend_unavailable_message(
                "cubecl",
                reason="execution='cubecl' runs on host-backed CPU/NumPy buffers via Rust CubeCL, not PyTorch GPU tensors",
            )
        )
    elif exec_mode in ("simd", "scalar") and all_accelerator:
        if not getattr(opt, "_warned_gpu_exec_fallback", False):
            logger.warning(
                "LuminaV: execution='%s' is not used on PyTorch GPU tensors; routing to PyTorch 'eager' backend.",
                exec_mode,
            )
            opt._warned_gpu_exec_fallback = True
        exec_mode = "eager"

    has_master = (opts.master_mode > 0) and any(p.dtype != torch.float32 for p in params_with_grad)
    m_list: Optional[List[Tensor]] = (
        [mp if mp is not None else p for mp, p in zip(master_params, params_with_grad)]
        if has_master
        else None
    )
    v_list: List[Optional[Tensor]] = exp_avg_sqs if opts.is_dual else []
    allow_collectives = not bool(getattr(opt, "_in_backward_no_collectives", False))
    params_l, grads_l, exp_avgs_l, v_list_l, m_list_l, shard_groups, shard_offsets = prepare_fsdp_local_views(
        params_with_grad, grads, exp_avgs, v_list, m_list,
        fsdp_sync=opts.fsdp_sync, use_sr=opts.use_sr, allow_collectives=allow_collectives,
    )
    if not allow_collectives and opts.fsdp_sync:
        opts = replace(opts, fsdp_sync=False)

    if exec_mode == "triton" and HAS_TRITON and all_accelerator:
        completed_indices: Set[int] = set()
        try:
            dispatch_triton_group(
                opt, opts, params_l, grads_l, exp_avgs_l, v_list_l, m_list_l,
                steps, scratches, orig_indices=orig_indices, completed_indices=completed_indices,
                shard_groups=shard_groups, shard_offsets=shard_offsets,
            )
            opt._last_backend = "triton"
            return
        except Exception as exc:
            err_line = str(exc).strip().splitlines()[0] if str(exc).strip() else "Execution failed"
            if requested_mode == "triton":
                raise RuntimeError(backend_unavailable_message("triton", reason=err_line)) from exc
            if not getattr(opt, "_warned_triton_failure", False):
                logger.warning("LuminaV: Triton dispatch failed (%s), falling back to eager.", err_line)
                opt._warned_triton_failure = True

            uncompleted = [
                i
                for i in range(len(params_l))
                if (orig_indices[i] if orig_indices is not None else i) not in completed_indices
            ]
            if not uncompleted:
                opt._last_backend = "triton"
                return
            for idx_u in uncompleted:
                scratches[idx_u][:3].zero_()
                scratches[idx_u][5].zero_()
                st_u = int(steps[idx_u].item() if isinstance(steps[idx_u], torch.Tensor) else steps[idx_u])
                if st_u <= 1:
                    scratches[idx_u][3:4].fill_(1.0)
                    scratches[idx_u][4:5].fill_(1.0)
            step_eager_group(
                opt, opts,
                [params_l[i] for i in uncompleted],
                [grads_l[i] for i in uncompleted],
                [exp_avgs_l[i] for i in uncompleted],
                [v_list_l[i] for i in uncompleted] if opts.is_dual else [],
                [m_list_l[i] for i in uncompleted] if m_list_l is not None else None,
                [steps[i] for i in uncompleted],
                [scratches[i] for i in uncompleted],
                orig_indices=[orig_indices[i] if orig_indices is not None else i for i in uncompleted],
                shard_groups=[shard_groups[i] for i in uncompleted],
                shard_offsets=[shard_offsets[i] for i in uncompleted],
            )
            opt._last_backend = "eager"
            return

    step_eager_group(
        opt, opts, params_l, grads_l, exp_avgs_l, v_list_l, m_list_l,
        steps, scratches, orig_indices=orig_indices, shard_groups=shard_groups,
        shard_offsets=shard_offsets,
    )
    opt._last_backend = "eager"
