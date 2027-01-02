from __future__ import annotations

from typing import Any

from ..cli import help
from .autotune import (
    AutoTune,
    MemoryPriority,
    ModelProfile,
    PruningMode,
    ScheduleSpec,
    SearchStrategy,
    TuneStrategy,
)
from .config import BoundType, BufferMode, ExecutionMode, MasterWeights, MomentumType, VarianceType
from .fp16_scaler import FusedFP16GradScaler
from .in_backward import InBackwardController, attach_in_backward
from .luminav import LuminaV
from .version import MATH_VERSION, get_math_version

__all__ = [
    "AutoTune",
    "BoundType",
    "BufferMode",
    "ExecutionMode",
    "FusedFP16GradScaler",
    "InBackwardController",
    "LuminaV",
    "MATH_VERSION",
    "MasterWeights",
    "MemoryPriority",
    "ModelProfile",
    "MomentumType",
    "PruningMode",
    "ScheduleSpec",
    "SearchStrategy",
    "TuneStrategy",
    "VarianceType",
    "attach_in_backward",
    "get_math_version",
    "help",
]


def __getattr__(name: str) -> Any:
    from .migration import removed_optimizer_attr_message

    msg = removed_optimizer_attr_message(name)
    if msg is not None:
        raise AttributeError(msg)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(__all__)
