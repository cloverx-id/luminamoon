"""Dynamic loss scaler paired with fused FP32-register unscaling in ``LuminaV``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .validation import HAS_TORCH, torch

if TYPE_CHECKING:
    from torch import Tensor
    from torch.optim import Optimizer

__all__ = ["FusedFP16GradScaler"]


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool ({value!r}).")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def _validate_grad_scale(grad_scale: Any) -> float:
    if isinstance(grad_scale, bool):
        raise ValueError(f"grad_scale must be a positive finite number, not bool ({grad_scale!r}).")
    if isinstance(grad_scale, (int, float)):
        val = float(grad_scale)
    elif HAS_TORCH and torch is not None and isinstance(grad_scale, torch.Tensor):
        t_scale: Any = grad_scale
        if t_scale.numel() != 1:
            raise ValueError(f"grad_scale tensor must contain exactly 1 element, got shape {tuple(t_scale.shape)}.")
        val = float(t_scale.detach().item())
    else:
        val = float(grad_scale)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"grad_scale must be positive and finite, got {grad_scale!r}.")
    return val


class FusedFP16GradScaler:
    """Dynamic loss scaler paired with ``LuminaV.step(grad_scale=...)``.

    Checks gradient finiteness across all parameters (with optional DDP ``all_reduce`` sync)
    without mutating ``p.grad`` in place, then passes the active scale directly into
    ``LuminaV`` so unscaling happens inside FP32 registers.
    """

    def __init__(
        self,
        init_scale: float = 1024.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        *,
        min_scale: float = 1.0,
        max_scale: float = 65536.0,
        enabled: bool = True,
    ) -> None:
        s0 = _as_finite_float(init_scale, "init_scale")
        gf = _as_finite_float(growth_factor, "growth_factor")
        bf = _as_finite_float(backoff_factor, "backoff_factor")
        s_min = _as_finite_float(min_scale, "min_scale")
        s_max = _as_finite_float(max_scale, "max_scale")
        if s0 <= 0.0 or s_min <= 0.0 or s_max < s_min:
            raise ValueError("init_scale, min_scale, and max_scale must be positive with max_scale >= min_scale.")
        if gf <= 1.0:
            raise ValueError(f"growth_factor must be > 1.0, got {gf}.")
        if not (0.0 < bf < 1.0):
            raise ValueError(f"backoff_factor must be in (0, 1), got {bf}.")
        if int(growth_interval) < 1:
            raise ValueError(f"growth_interval must be >= 1, got {growth_interval}.")

        self._scale = min(max(s0, s_min), s_max)
        self._growth_factor = gf
        self._backoff_factor = bf
        self._growth_interval = int(growth_interval)
        self._min_scale = s_min
        self._max_scale = s_max
        self._enabled = bool(enabled)
        self._growth_tracker = 0
        self._last_step_skipped = False
        self._pending_update = False
        self._total_skipped = 0

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def last_step_skipped(self) -> bool:
        return self._last_step_skipped

    @property
    def total_skipped(self) -> int:
        return self._total_skipped

    def get_scale(self) -> float:
        return self._scale if self._enabled else 1.0

    def get_growth_tracker(self) -> int:
        return self._growth_tracker

    def scale(self, outputs: Any) -> Any:
        if not self._enabled:
            return outputs
        if isinstance(outputs, tuple):
            return tuple(t * self._scale for t in outputs)
        if isinstance(outputs, list):
            return [t * self._scale for t in outputs]
        if HAS_TORCH and torch is not None and isinstance(outputs, torch.Tensor):
            t_out: Any = outputs
            return t_out * self._scale
        raise TypeError(f"Unsupported outputs type for scale(): {type(outputs).__name__}")

    def has_inf_or_nan(
        self,
        optimizer: Optimizer,
        *,
        sync_distributed: bool = True,
        grads: Optional[Any] = None,
    ) -> bool:
        if not self._enabled:
            return False
        if not (HAS_TORCH and torch is not None):
            raise ImportError("FusedFP16GradScaler requires PyTorch.")
        grads_by_dev: Dict[Any, List[Any]] = {}
        if grads is None:
            for group in optimizer.param_groups:
                for p in group["params"]:
                    g = p.grad
                    if g is not None and g.numel() > 0:
                        grads_by_dev.setdefault(g.device, []).append(g.detach())
        else:
            raw_iter = grads.values() if isinstance(grads, dict) else grads
            for g in raw_iter:
                if isinstance(g, torch.Tensor) and g.numel() > 0:
                    grads_by_dev.setdefault(g.device, []).append(g.detach())

        found_inf = False
        sync_dev: Optional[Any] = None
        foreach_norm = getattr(torch, "_foreach_norm", None)
        for dev, dev_grads in grads_by_dev.items():
            sync_dev = dev
            if foreach_norm is not None:
                norms = foreach_norm(dev_grads, ord=float("inf"))
                finite_all = bool(torch.isfinite(torch.stack(norms)).all().item())
            else:
                finite_all = all(bool(torch.isfinite(g).all().item()) for g in dev_grads)
            if not finite_all:
                found_inf = True
                break

        if (
            sync_distributed
            and hasattr(torch, "distributed")
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            flag_dev = sync_dev
            if flag_dev is None:
                for grp in optimizer.param_groups:
                    for p in grp.get("params", ()):
                        if isinstance(p, torch.Tensor):
                            flag_dev = p.device
                            break
                    if flag_dev is not None:
                        break
            if flag_dev is None:
                if torch.cuda.is_available() and str(torch.distributed.get_backend()).lower() == "nccl":
                    flag_dev = torch.device("cuda", torch.cuda.current_device())
                else:
                    flag_dev = torch.device("cpu")
            flag = torch.tensor([1 if found_inf else 0], dtype=torch.int32, device=flag_dev)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            found_inf = bool(int(flag.item()) > 0)
        return found_inf

    def step(self, optimizer: Any, *args: Any, sync_distributed: bool = True, **kwargs: Any) -> Optional[float]:
        if args or kwargs.get("closure") is not None:
            raise NotImplementedError(
                "FusedFP16GradScaler.step() does not support closures; compute scaled loss and call backward() before scaler.step()."
            )
        if not self._enabled:
            self._last_step_skipped = False
            self._pending_update = False
            return optimizer.step(**kwargs)

        found_inf = self.has_inf_or_nan(optimizer, sync_distributed=sync_distributed, grads=kwargs.get("grads"))
        self._last_step_skipped = found_inf
        self._pending_update = True
        if found_inf:
            return None
        return optimizer.step(grad_scale=self._scale, **kwargs)

    def update(self, new_scale: Optional[float] = None) -> None:
        if not self._enabled:
            return
        if new_scale is not None:
            val = _validate_grad_scale(new_scale)
            self._scale = min(max(val, self._min_scale), self._max_scale)
            self._growth_tracker = 0
            self._pending_update = False
            return
        if not self._pending_update:
            return
        self._pending_update = False
        if self._last_step_skipped:
            self._scale = max(self._scale * self._backoff_factor, self._min_scale)
            self._growth_tracker = 0
            self._total_skipped += 1
        else:
            self._growth_tracker += 1
            if self._growth_tracker >= self._growth_interval:
                self._scale = min(self._scale * self._growth_factor, self._max_scale)
                self._growth_tracker = 0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "scale": self._scale,
            "growth_factor": self._growth_factor,
            "backoff_factor": self._backoff_factor,
            "growth_interval": self._growth_interval,
            "min_scale": self._min_scale,
            "max_scale": self._max_scale,
            "growth_tracker": self._growth_tracker,
            "total_skipped": self._total_skipped,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if not self._enabled:
            return
        scale = _validate_grad_scale(state_dict["scale"])
        gf = _as_finite_float(state_dict["growth_factor"], "growth_factor")
        bf = _as_finite_float(state_dict["backoff_factor"], "backoff_factor")
        gi = int(state_dict["growth_interval"])
        min_s = _as_finite_float(state_dict.get("min_scale", self._min_scale), "min_scale")
        max_s = _as_finite_float(state_dict.get("max_scale", self._max_scale), "max_scale")
        if gf <= 1.0:
            raise ValueError(f"growth_factor must be > 1.0, got {gf}")
        if not (0.0 < bf < 1.0):
            raise ValueError(f"backoff_factor must be in (0, 1), got {bf}")
        if gi < 1:
            raise ValueError(f"growth_interval must be >= 1, got {gi}")
        if min_s <= 0.0 or max_s < min_s:
            raise ValueError(f"Require 0 < min_scale <= max_scale, got ({min_s}, {max_s})")
        self._scale = min(max(scale, min_s), max_s)
        self._growth_factor = gf
        self._backoff_factor = bf
        self._growth_interval = gi
        self._min_scale = min_s
        self._max_scale = max_s
        self._growth_tracker = max(0, int(state_dict.get("growth_tracker", 0)))
        self._total_skipped = max(0, int(state_dict.get("total_skipped", 0)))
        self._last_step_skipped = False
        self._pending_update = False
