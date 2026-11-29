from __future__ import annotations

import os
import threading
import warnings

_SUPPRESS_VALUES = frozenset({"1", "true", "yes", "on"})
_WARNED_LOCK = threading.Lock()
_WARNED_FEATURES: set[str] = set()


class LuminaExperimentalWarning(UserWarning):
    """Warning emitted once per feature when using luminamoon.experimental APIs."""


def _is_experimental_warning_suppressed() -> bool:
    for env_key in ("LUMINAMOON_SUPPRESS_EXPERIMENTAL_WARNINGS", "LUMINAMOON_SUPPRESS_WARNINGS"):
        if os.environ.get(env_key, "").strip().lower() in _SUPPRESS_VALUES:
            return True
    return False


def warn_experimental(
    feature: str,
    detail: str = "",
    *,
    warn: bool = True,
    stacklevel: int = 3,
) -> None:
    """Emit a one-time experimental notice for a feature unless suppressed."""
    if not warn or _is_experimental_warning_suppressed():
        return
    with _WARNED_LOCK:
        if feature in _WARNED_FEATURES:
            return
        _WARNED_FEATURES.add(feature)
    suffix = f" {detail}" if detail else ""
    warnings.warn(
        f"{feature} is experimental and its API or numerical behavior may change before v2.1.{suffix} "
        "Pass warn=False, filter LuminaExperimentalWarning, or set "
        "LUMINAMOON_SUPPRESS_EXPERIMENTAL_WARNINGS=1 to suppress.",
        LuminaExperimentalWarning,
        stacklevel=stacklevel,
    )


def reset_experimental_warnings() -> None:
    """Clear the per-feature warning cache (primarily for unit tests)."""
    with _WARNED_LOCK:
        _WARNED_FEATURES.clear()


__all__ = [
    "LuminaExperimentalWarning",
    "reset_experimental_warnings",
    "warn_experimental",
]
