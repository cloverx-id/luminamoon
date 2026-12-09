"""Adaptive filter reordering wrapper for `QualityFilter` and custom predicates (Velox Sec. 4.3.1 / 4.5.1)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union, overload

from luminamoon.data.quality import QualityFilter

from .._warnings import warn_experimental

TextPredicate = Callable[[str], bool]


@dataclass
class _FilterArm:
    name: str
    fn: TextPredicate
    calls: int = 0
    rejects: int = 0
    total_ns: int = 0

    def priority_score(self) -> float:
        # Velox cost/selectivity heuristic: higher reject probability per unit time runs earlier.
        reject_rate = (self.rejects + 0.5) / (self.calls + 1.0)
        mean_ns = (self.total_ns + 50.0) / (self.calls + 1.0)
        return reject_rate / mean_ns


class AdaptiveQualityFilter:
    """Experimental cost-and-selectivity adaptive filter reordering over production ``QualityFilter``.

    Evaluates a conjunction (logical ``AND``) of text predicates and periodically reorders them
    by cumulative observed ``reject_rate / mean_cost`` so cheap high-selectivity checks
    short-circuit first while returning the same boolean decision as fixed-order evaluation.
    Uses atomic tuple replacement so concurrent readers never observe a mid-sort empty list.
    Note: cumulative counters target stationary streams (sliding-window/EWMA decay is future work).
    """

    def __init__(
        self,
        predicates: Optional[Sequence[Tuple[str, TextPredicate]]] = None,
        *,
        quality_filter: Optional[QualityFilter] = None,
        reorder_every: int = 256,
        warn: bool = True,
    ) -> None:
        if isinstance(reorder_every, bool) or not isinstance(reorder_every, int) or reorder_every <= 0:
            raise ValueError(f"reorder_every must be a positive integer, got {reorder_every!r}.")
        warn_experimental("luminamoon.experimental.data.AdaptiveQualityFilter", warn=warn, stacklevel=3)

        arms: List[_FilterArm] = []
        seen_names: set[str] = set()
        if quality_filter is not None:
            arms.append(_FilterArm(name="quality_filter", fn=quality_filter.is_high_quality))
            seen_names.add("quality_filter")
        if predicates is not None:
            for name, fn in predicates:
                if not isinstance(name, str) or not name.strip() or not callable(fn):
                    raise ValueError(f"Each predicate must be a (non-empty str, callable) pair, got {name!r}.")
                if name in seen_names:
                    raise ValueError(f"Duplicate predicate name: {name!r}.")
                seen_names.add(name)
                arms.append(_FilterArm(name=name, fn=fn))
        if not arms:
            raise ValueError("AdaptiveQualityFilter requires quality_filter and/or at least one predicate.")

        self._arms: Tuple[_FilterArm, ...] = tuple(arms)
        self._lock = threading.Lock()
        self.reorder_every = int(reorder_every)
        self._seen = 0

    @property
    def current_order(self) -> Tuple[str, ...]:
        """Return predicate names in their current evaluation order."""
        return tuple(arm.name for arm in self._arms)

    def _maybe_reorder(self) -> None:
        with self._lock:
            self._seen += 1
            if (self._seen % self.reorder_every) == 0:
                self._arms = tuple(sorted(self._arms, key=lambda a: a.priority_score(), reverse=True))

    def passes(self, text: str) -> bool:
        """Return True iff every configured predicate accepts ``text``."""
        arms = self._arms
        passed = True
        for arm in arms:
            t0 = time.perf_counter_ns()
            ok = bool(arm.fn(text))
            dt = max(time.perf_counter_ns() - t0, 1)
            with self._lock:
                arm.calls += 1
                arm.total_ns += dt
                if not ok:
                    arm.rejects += 1
            if not ok:
                passed = False
                break
        self._maybe_reorder()
        return passed

    def is_high_quality(self, text: str) -> bool:
        """Drop-in alias matching ``QualityFilter.is_high_quality``."""
        return self.passes(text)

    @overload
    def __call__(self, target: str) -> bool: ...  # pyright: ignore[reportOverlappingOverload]

    @overload
    def __call__(self, target: Sequence[str]) -> List[str]: ...

    def __call__(self, target: Union[str, Sequence[str]]) -> Union[bool, List[str]]:
        if isinstance(target, str):
            return self.passes(target)
        return self.filter_batch(target)

    def filter_flags(self, texts: Iterable[str]) -> List[bool]:
        """Return per-document boolean acceptance flags matching ``QualityFilter.filter_flags``."""
        return [self.passes(t) for t in texts]

    def filter_batch(self, texts: Iterable[str]) -> List[str]:
        """Filter an iterable of documents, preserving input order."""
        return [t for t in texts if self.passes(t)]

    def filter_stats(self) -> List[Dict[str, float | int | str]]:
        """Return observed call count, reject rate, and average latency (ns) per predicate."""
        stats: List[Dict[str, float | int | str]] = []
        for arm in self._arms:
            calls = arm.calls
            stats.append(
                {
                    "name": arm.name,
                    "calls": calls,
                    "rejects": arm.rejects,
                    "reject_rate": (arm.rejects / calls) if calls else 0.0,
                    "mean_ns": (arm.total_ns / calls) if calls else 0.0,
                }
            )
        return stats


__all__ = ["AdaptiveQualityFilter", "TextPredicate"]
