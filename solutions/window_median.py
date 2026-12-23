"""Sliding window median — two multisets (max-heap low, min-heap high), lazy rebalance.

The repo already has ``streaming_median.py`` and ``median_stream.py`` (two heaps
over the WHOLE stream). This module adds the SLIDING WINDOW version: a fixed
window of k elements moves across the data, and after every slide the median
of the CURRENT window is needed in O(log n) — not O(k log k) re-sorting.

  - ``WindowMedian(k)``: ``push(x)`` adds an element and returns the current
    window's median (None until k elements are in); ``slide_out(x)`` removes
    the leaving element. Two heaps partition the window: ``low`` (max-heap,
    holds the smaller half) and ``high`` (min-heap, the larger half). The
    invariant: len(low) == len(high) or len(low) == len(high) + 1, and every
    low element <= every high element.

  - LAZY deletion is the trick that makes sliding cheap: heaps don't support
    arbitrary delete, so removals are recorded in a ``delayed`` map with counts;
    when a heap top is stale (its count says it's gone), pop it lazily before
    use. ``prune(heap)`` does exactly that — the classic "lazy deletion" pattern
    from kth-smallest implementations.

  - ``rebalance()``: restore the size invariant after every push/slide-out.
    The balance rule is EXPLICIT (unlike a black-box median): low may hold at
    most one more element than high, and no low element may exceed a high
    element. Both violations are fixed by moving extremes between heaps.

  - ``window_median_brute(values)``: sorted-window reference for cross-checks.

Why a separate module: the whole-stream medians answer "what's the median of
everything seen"; this answers "what's the median of the LAST k" — the metric
behind sliding-window analytics, stock-price charts, and streaming quantiles.
The lazy-deletion + explicit-invariant combination is the part people get wrong
(their first attempt either re-sorts per slide or forgets stale tops).

Public surface: WindowMedian, window_median_brute, WindowMedianError.

Time O(log n) per push/slide. Space O(n).
"""

from __future__ import annotations

import heapq

__all__ = ["WindowMedian", "window_median_brute", "WindowMedianError"]


class WindowMedianError(ValueError):
    """Bad k: non-positive."""


class WindowMedian:
    """Sliding-window median via two heaps with lazy deletion."""

    def __init__(self, k: int):
        if k <= 0:
            raise WindowMedianError(f"k must be positive, got {k}")
        self.k = k
        # low: max-heap (negated) of the smaller half; high: min-heap of the larger half.
        self._low: list[float] = []
        self._high: list[float] = []
        # Delayed-deletion bookkeeping: value -> count of pending removals per heap side.
        self._delayed_low: dict[float, int] = {}
        self._delayed_high: dict[float, int] = {}
        self._low_size = 0          # logical sizes (excluding delayed removals)
        self._high_size = 0
        self._window: list[float] = []   # the actual window contents (for brute checks)

    def _prune_low(self) -> None:
        """Pop stale tops from low until the top is live (or the heap empties)."""
        while self._low:
            top = -self._low[0]
            if self._delayed_low.get(top, 0) > 0:
                self._delayed_low[top] -= 1
                heapq.heappop(self._low)
            else:
                break

    def _prune_high(self) -> None:
        while self._high:
            top = self._high[0]
            if self._delayed_high.get(top, 0) > 0:
                self._delayed_high[top] -= 1
                heapq.heappop(self._high)
            else:
                break

    def _top_low(self) -> float | None:
        self._prune_low()
        return -self._low[0] if self._low else None

    def _top_high(self) -> float | None:
        self._prune_high()
        return self._high[0] if self._high else None

    def push(self, x: float) -> float | None:
        """Add ``x`` to the window; return the current median (None until k elements).

        Insert into low or high by comparison with the current tops, record the
        size, then rebalance. O(log n). Once the window exceeds k elements the
        OLDEST is auto-evicted (true sliding-window semantics) — call slide_out
        explicitly only when evicting a non-oldest element.
        """
        self._window.append(x)
        if not self._low or x <= self._top_low():
            heapq.heappush(self._low, -x)
            self._low_size += 1
        else:
            heapq.heappush(self._high, x)
            self._high_size += 1
        self._rebalance()
        # Auto-evict: keep the window at exactly k (the classic sliding window).
        while len(self._window) > self.k:
            self.slide_out(self._window[0])
        if len(self._window) < self.k:
            return None
        return self.median()

    def slide_out(self, x: float) -> float | None:
        """Remove one occurrence of ``x`` from the window; return the new median.

        The removal is DELAYED: the value's count goes up in the owning heap's
        delayed map; the next time that heap's top is needed, stale entries pop
        lazily. This is why sliding stays O(log n) — heaps have no arbitrary
        delete, so deletion rides along with the next access.

        Ownership: x belongs to whichever side would hold it given the CURRENT
        tops (x <= low-top -> low, else high). When x is buried under a top in
        its heap (not the top itself), the delayed count still applies — the
        prune step removes it whenever it surfaces. The size counters are what
        the median reads, so they must decrement on the correct side: compare
        x against BOTH tops and pick the side whose logical range contains x.
        """
        self._window.remove(x)
        lo_top = self._top_low()
        hi_top = self._top_high()
        # Ownership rule: x is in low's half iff x <= low-top (low holds the
        # smaller half). Buried elements still belong to their side — the
        # delayed map is per-value, and prune removes them when they surface.
        if lo_top is not None and x <= lo_top:
            self._delayed_low[x] = self._delayed_low.get(x, 0) + 1
            self._low_size -= 1
        else:
            self._delayed_high[x] = self._delayed_high.get(x, 0) + 1
            self._high_size -= 1
        self._rebalance()
        if len(self._window) < self.k:
            return None
        return self.median()

    def _rebalance(self) -> None:
        """Restore the explicit invariant: sizes within one, and low-top <= high-top.

        Size rule: len(low) in {len(high), len(high)+1}. Order rule: max(low) <=
        min(high). Violations move the offending extreme to the other side.
        """
        # Fix size first (low gets the extra when odd).
        if self._low_size > self._high_size + 1:
            self._move_low_to_high()
        elif self._high_size > self._low_size:
            self._move_high_to_low()
        # Fix order: low's top must not exceed high's top.
        lo_top = self._top_low()
        hi_top = self._top_high()
        if lo_top is not None and hi_top is not None and lo_top > hi_top:
            self._move_low_to_high()

    def _move_low_to_high(self) -> None:
        self._prune_low()
        if not self._low:
            return
        v = -heapq.heappop(self._low)
        heapq.heappush(self._high, v)
        self._low_size -= 1
        self._high_size += 1

    def _move_high_to_low(self) -> None:
        self._prune_high()
        if not self._high:
            return
        v = heapq.heappop(self._high)
        heapq.heappush(self._low, -v)
        self._high_size -= 1
        self._low_size += 1

    def median(self) -> float | None:
        """Median of the current window. None when fewer than k elements are in."""
        if len(self._window) < self.k:
            return None
        lo_top = self._top_low()
        hi_top = self._top_high()
        if lo_top is None and hi_top is None:
            return None
        if self._low_size > self._high_size:
            return float(lo_top)
        if lo_top is None:
            return float(hi_top)
        return (lo_top + hi_top) / 2.0

    def window(self) -> list[float]:
        """Current window contents (insertion order). Diagnostic/tests."""
        return list(self._window)


def window_median_brute(values: list[float], k: int) -> list[float | None]:
    """Reference: sort each window. O(n * k log k). For cross-checks."""
    out: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < k:
            out.append(None)
            continue
        win = sorted(values[i + 1 - k : i + 1])
        mid = k // 2
        out.append(win[mid] if k % 2 else (win[mid - 1] + win[mid]) / 2.0)
    return out