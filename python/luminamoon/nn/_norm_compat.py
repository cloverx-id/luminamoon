"""Backward-compatibility deprecation alias for `RaBatchNorm2d` -> `L1BatchNorm2d`."""

from __future__ import annotations

import os
import warnings
from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .norm import L1BatchNorm2d as _L1BatchNorm2dBase


def _warn_ra_batch_norm2d_deprecated(stacklevel: int = 3) -> None:
    if os.environ.get("LUMINAMOON_SUPPRESS_WARNINGS", "").strip().lower() in ("1", "true", "yes", "on"):
        return
    warnings.warn(
        "RaBatchNorm2d is deprecated and will be removed in 2.5.0 (minimum 3-minor compatibility window). "
        "Use L1BatchNorm2d instead, or set LUMINAMOON_SUPPRESS_WARNINGS=1 to silence this warning.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def make_deprecated_ra_batch_norm2d(target_cls: type[_L1BatchNorm2dBase]) -> type[_L1BatchNorm2dBase]:
    """Create the deprecated `RaBatchNorm2d` compatibility alias for `L1BatchNorm2d`."""
    alias_cls: Optional[type] = None

    class _DeprecatedRaBatchNorm2dMeta(type):
        # Preserve isinstance/issubclass compatibility with L1BatchNorm2d across the 3-minor window
        # without matching unrelated user subclasses of RaBatchNorm2d.
        def __instancecheck__(cls, instance: Any) -> bool:
            if cls is alias_cls:
                return isinstance(instance, target_cls)
            return super().__instancecheck__(instance)

        def __subclasscheck__(cls, subclass: type) -> bool:
            if cls is alias_cls:
                return issubclass(subclass, target_cls)
            return super().__subclasscheck__(subclass)

    class RaBatchNorm2d(target_cls, metaclass=_DeprecatedRaBatchNorm2dMeta):  # type: ignore[valid-type, misc]
        """Deprecated alias for `L1BatchNorm2d` (scheduled for removal in 2.5.0)."""

        def __init__(
            self,
            num_features: int,
            eps: float = 1e-5,
            momentum: Optional[float] = 0.1,
            affine: bool = True,
            track_running_stats: bool = True,
            device: Any = None,
            dtype: Any = None,
        ) -> None:
            _warn_ra_batch_norm2d_deprecated(stacklevel=3)
            super().__init__(
                num_features=num_features,
                eps=eps,
                momentum=momentum,
                affine=affine,
                track_running_stats=track_running_stats,
                device=device,
                dtype=dtype,
            )

    alias_cls = RaBatchNorm2d
    RaBatchNorm2d.__module__ = target_cls.__module__
    RaBatchNorm2d.__qualname__ = "RaBatchNorm2d"
    return RaBatchNorm2d
