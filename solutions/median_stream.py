"""Streaming median — two heaps with an EXPLICIT rebalance rule.

The repo already has ``streaming_median.py`` (two-heap median maintenance).
This module re-implements it with the rebalance rule stated as a named,
testable invariant instead of living inside the push logic:

  - ``low`` is a MAX-heap holding the smaller half (negated values, so heapq's
    min-heap behaves as max-heap); ``high`` is a MIN-heap holding the larger.
  - Rebalance rule (the explicit one): after every push, ``len(low)`` must be
    ``len(high)`` or ``len(high) + 1``. Violations are fixed by moving the
    extreme element of the overloaded heap to the other side. The median is
    then: even total -> midpoint of the two tops; odd -> low's top.

Why a separate module? Because the rule is the part people get wrong. Writing
it as ``_rebalance()`` with an assertion-style check makes the invariant
visible, and ``median_stream_brute`` (sorted insertion per push) gives the
cross-check that catches any drift between the heaps and reality.

Public surface:

  - MedianStream(): ``push(x)``, ``median()`` (None when empty), ``size``,
    ``invariant_holds()`` (the rebalance rule as a boolean — for tests and
    debugging), ``low_top()`` / ``high_top()`` peek helpers
  - median_stream_brute(values): sorted-insertion reference medians

Time O(log n) per push, O(1) median. Space O(n).
"""

from __future__ import annotations

import heapq

__all__ = ["MedianStream", "median_stream_brute"]


class MedianStream:
    """Two-heap streaming median with an explicit, checkable rebalance rule."""

    def __init__(self):
        self._low: list[float] = []   # max-heap (negated) — smaller half
        self._high: list[float] = []  # min-heap — larger half

    def push(self, x: float) -> None:
        """Alias of ``add`` (the streaming_median module's verb) so both modules share a surface."""
        self.add(x)

    def add(self, x: float) -> None:
        """Add ``x`` to the stream, then restore the rebalance invariant."""
        # Route by comparison with the current median (or low's top when empty).
        if not self._low or x <= -self._low[0]:
            heapq.heappush(self._low, -x)
        else:
            heapq.heappush(self._high, x)
        self._rebalance()

    def _rebalance(self) -> None:
        """Enforce: len(low) == len(high) or len(low) == len(high) + 1.

        Moves extremes between heaps until the rule holds. Each move restores
        the ordering invariant too (everything in low <= everything in high),
        because we only ever move an element that is >= low's max or <= high's
        min — the routing in push() plus this rule keeps the halves ordered.
        """
        while len(self._low) > len(self._high) + 1:
            heapq.heappush(self._high, -heapq.heappop(self._low))
        while len(self._high) > len(self._low):
            heapq.heappush(self._low, -heapq.heappop(self._high))

    def median(self) -> float:
        """Current median. Raises ValueError on the empty stream (matches streaming_median)."""
        if not self._low and not self._high:
            raise ValueError("median of an empty stream")
        if len(self._low) > len(self._high):
            return -self._low[0]
        return (-self._low[0] + self._high[0]) / 2

    def __len__(self) -> int:
        return len(self._low) + len(self._high)

    def median_or_none(self) -> float | None:
        """Median as None on empty (the streaming_median-compatible variant)."""
        if not self._low and not self._high:
            return None
        if len(self._low) > len(self._high):
            return -self._low[0]
        return (-self._low[0] + self._high[0]) / 2

    def invariant_holds(self) -> bool:
        """True when the rebalance rule holds right now (for tests/debug)."""
        return len(self._low) in (len(self._high), len(self._high) + 1)

    def low_top(self) -> float | None:
        """Max of the lower half (None when empty). Peek helper."""
        return -self._low[0] if self._low else None

    def high_top(self) -> float | None:
        """Min of the upper half (None when empty). Peek helper."""
        return self._high[0] if self._high else None

    @property
    def size(self) -> int:
        return len(self._low) + len(self._high)

    def ordering_holds(self) -> bool:
        """True when every element in low <= every element in high."""
        if not self._low or not self._high:
            return True
        return -self._low[0] <= self._high[0]


def median_stream_brute(values: list[float]) -> list[float | None]:
    """Reference: insert into a sorted list per push, read the middle. O(n^2 log n).

    Returns the median after each push (None for the empty prefix). The honest
    cross-check: any drift between the two-heap state and reality shows up
    immediately as a mismatch.
    """
    out: list[float | None] = []
    ordered: list[float] = []
    for x in values:
        # Sorted insertion (bisect would do; explicit loop keeps it obvious).
        pos = 0
        while pos < len(ordered) and ordered[pos] < x:
            pos += 1
        ordered.insert(pos, x)
        n = len(ordered)
        out.append(ordered[n // 2] if n % 2 == 1 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2)
    return out