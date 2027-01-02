"""Deprecated alias for ``LuminaVFP16FusedExperimental``.

Fused FP32-register ``grad_scale`` unscaling has graduated into stable
``luminamoon.optimizer.LuminaV`` (paired with ``luminamoon.optimizer.FusedFP16GradScaler``).
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Iterable, Literal, Optional, Tuple, Union

from torch import Tensor

from luminamoon.optimizer import LuminaV
from luminamoon.optimizer.autotune import _UNSET
from luminamoon.optimizer.config import BoundType, BufferMode, ExecutionMode, MomentumType

from .fp16_scaler import FusedFP16GradScaler

MasterWeightsMode = Literal["none", "semi", "full"]
VarianceType = Literal["rtv", "standard"]

__all__ = ["FusedFP16GradScaler", "LuminaVFP16FusedExperimental", "MasterWeightsMode", "VarianceType"]


class LuminaVFP16FusedExperimental(LuminaV):
    """Deprecated alias for ``luminamoon.optimizer.LuminaV`` with fused FP16 ``grad_scale``."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 8e-2,
        *,
        buffer: BufferMode = 2,
        momentum_type: MomentumType = "standard",
        lam: float = 0.30,
        bound: bool = True,
        bound_type: BoundType = "coordinate",
        bound_ratio: float = 0.05,
        bound_floor: float = 1e-2,
        variance_type: VarianceType = "rtv",
        variance_temper: float = 3.0,
        tau: float = 0.8,
        cautious: bool = True,
        cautious_ema_beta: Optional[float] = None,
        cautious_clamp_min: float = 0.5,
        cautious_weight_decay: bool = False,
        master_weights: MasterWeightsMode = "none",
        fp16_b_safe_ratio: Optional[float] = None,
        fp16_b_safe_floor: Optional[float] = None,
        stochastic_rounding: bool = True,
        execution: ExecutionMode = "auto",
        fused_single_pass: bool = True,
        fuse_tensors: bool = False,
        bucket_cap_mb: Optional[float] = None,
        prewarm_jit: bool = False,
        ema_decay: Optional[Union[float, str]] = "auto",
        fsdp_sync: bool = False,
        seed: int = 1337,
        tuning: Optional[Any] = None,
        warn: bool = True,
    ) -> None:
        if warn:
            warnings.warn(
                "luminamoon.experimental.optimizer.LuminaVFP16FusedExperimental has graduated to stable. "
                "Use luminamoon.optimizer.LuminaV directly with luminamoon.optimizer.FusedFP16GradScaler instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            cautious_weight_decay=bool(cautious_weight_decay),
            variance_type=variance_type,
            variance_temper=variance_temper,
            momentum_type=momentum_type,
            tau=tau,
            lam=lam,
            cautious=bool(cautious),
            cautious_clamp_min=cautious_clamp_min,
            buffer=buffer,
            stochastic_rounding=bool(stochastic_rounding),
            bound=bool(bound),
            bound_type=bound_type,
            bound_ratio=bound_ratio,
            bound_floor=bound_floor,
            master_weights=master_weights,
            execution=execution,
            fused_single_pass=bool(fused_single_pass),
            fuse_tensors=bool(fuse_tensors),
            bucket_cap_mb=_UNSET if bucket_cap_mb is None else float(bucket_cap_mb),
            prewarm_jit=bool(prewarm_jit),
            ema_decay=ema_decay,
            fsdp_sync=bool(fsdp_sync),
            seed=int(seed),
            tuning=tuning,
            cautious_ema_beta=cautious_ema_beta,
            fp16_b_safe_ratio=fp16_b_safe_ratio,
            fp16_b_safe_floor=fp16_b_safe_floor,
        )

    def step(  # type: ignore[override]
        self,
        closure: Optional[Callable[[], float]] = None,
        *,
        grad_scale: Union[float, int, Tensor] = 1.0,
    ) -> Optional[float]:
        return super().step(closure, grad_scale=grad_scale)
