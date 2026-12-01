from __future__ import annotations

import math
from typing import Any, List, Optional

from .._warnings import warn_experimental


def apply_scaled_weight_decay(
    optimizer: Any,
    lr_max: float,
    base_weight_decays: Optional[List[float]] = None,
    *,
    warn: bool = False,
) -> List[float]:
    """Scale each param group's weight_decay proportionally to lr / lr_max.

    Returns the effective weight decay applied to each parameter group.
    """
    if warn:
        warn_experimental("luminamoon.experimental.optimizer.apply_scaled_weight_decay", stacklevel=3)
    if not math.isfinite(lr_max) or lr_max <= 0.0:
        raise ValueError(f"lr_max must be finite and positive, got {lr_max}.")

    groups = optimizer.param_groups
    if base_weight_decays is not None and len(base_weight_decays) != len(groups):
        raise ValueError(
            f"base_weight_decays length ({len(base_weight_decays)}) does not match "
            f"param_groups length ({len(groups)})."
        )

    effective: List[float] = []
    for idx, group in enumerate(groups):
        base_wd = (
            float(base_weight_decays[idx])
            if base_weight_decays is not None
            else float(group.get("_swd_base_weight_decay", group.get("weight_decay", 0.0)))
        )
        group["_swd_base_weight_decay"] = base_wd
        lr = float(group.get("lr", 0.0))
        wd_eff = base_wd * (lr / lr_max) if lr > 0.0 else 0.0
        group["weight_decay"] = wd_eff
        effective.append(wd_eff)
    return effective


class ScaledWeightDecayScheduler:
    """Experimental Python-layer helper implementing Scaled Weight Decay (SWD).

    Call ``step()`` right after ``lr_scheduler.step()`` to keep
    ``weight_decay = base_weight_decay * (lr / lr_max)`` across all param groups
    without modifying any optimizer kernel.
    """

    def __init__(
        self,
        optimizer: Any,
        lr_max: float,
        *,
        base_weight_decays: Optional[List[float]] = None,
        warn: bool = True,
    ) -> None:
        warn_experimental("luminamoon.experimental.optimizer.ScaledWeightDecayScheduler", warn=warn, stacklevel=3)
        if not math.isfinite(lr_max) or lr_max <= 0.0:
            raise ValueError(f"lr_max must be finite and positive, got {lr_max}.")
        self.optimizer = optimizer
        self.lr_max = float(lr_max)
        if base_weight_decays is not None:
            if len(base_weight_decays) != len(optimizer.param_groups):
                raise ValueError("base_weight_decays length must match optimizer.param_groups.")
            self.base_weight_decays = [float(w) for w in base_weight_decays]
        else:
            self.base_weight_decays = [float(g.get("weight_decay", 0.0)) for g in optimizer.param_groups]

    def step(self) -> List[float]:
        """Update each group's weight_decay using its current learning rate."""
        return apply_scaled_weight_decay(
            self.optimizer,
            self.lr_max,
            self.base_weight_decays,
            warn=False,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "lr_max": self.lr_max,
            "base_weight_decays": list(self.base_weight_decays),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        lr_max = float(state_dict["lr_max"])
        if not math.isfinite(lr_max) or lr_max <= 0.0:
            raise ValueError(f"lr_max must be finite and positive, got {lr_max}.")
        base_wds = [float(w) for w in state_dict["base_weight_decays"]]
        if len(base_wds) != len(self.optimizer.param_groups):
            raise ValueError(
                f"base_weight_decays length ({len(base_wds)}) does not match "
                f"optimizer.param_groups length ({len(self.optimizer.param_groups)})."
            )
        self.lr_max = lr_max
        self.base_weight_decays = base_wds


__all__ = ["ScaledWeightDecayScheduler", "apply_scaled_weight_decay"]
