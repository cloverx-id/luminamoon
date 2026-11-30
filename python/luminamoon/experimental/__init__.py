from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ._capabilities import (
    LowBitCapabilities,
    detect_lowbit_capabilities,
)
from ._warnings import (
    LuminaExperimentalWarning,
    reset_experimental_warnings,
    warn_experimental,
)

if TYPE_CHECKING:
    from . import data, nn, optimizer

_SUBMODULES = frozenset({"data", "nn", "optimizer"})

__all__ = [
    "LowBitCapabilities",
    "LuminaExperimentalWarning",
    "data",
    "detect_lowbit_capabilities",
    "nn",
    "optimizer",
    "reset_experimental_warnings",
    "warn_experimental",
]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
