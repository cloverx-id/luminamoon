"""Deprecated alias for ``FusedFP16GradScaler`` promoted to ``luminamoon.optimizer``."""

from __future__ import annotations

import warnings

from luminamoon.optimizer.fp16_scaler import (
    FusedFP16GradScaler as _StableFusedFP16GradScaler,
    _as_finite_float,
    _validate_grad_scale,
)

__all__ = ["FusedFP16GradScaler"]


class FusedFP16GradScaler(_StableFusedFP16GradScaler):
    """Deprecated alias for ``luminamoon.optimizer.FusedFP16GradScaler``."""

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
        warn: bool = True,
    ) -> None:
        if warn:
            warnings.warn(
                "luminamoon.experimental.optimizer.FusedFP16GradScaler has graduated to stable. "
                "Use luminamoon.optimizer.FusedFP16GradScaler instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        super().__init__(
            init_scale=init_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            min_scale=min_scale,
            max_scale=max_scale,
            enabled=enabled,
        )
