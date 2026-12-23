"""Fenwick variant — range-MIN tree (point update, range-min query).

The repo already has ``fenwick.py`` (range SUM: point update + prefix/range sum).
This module adds the variant that breaks the classic Fenwick trick: RANGE MIN.

Why it needs a different structure: the sum-Fenwick works because addition is
invertible — range sum = prefix(j) - prefix(i-1). Min is NOT invertible, so you
can't subtract prefixes. The standard fix for arbitrary point assignment is a
suffix-min Fenwick over the REVERSED array plus a shadow array: tree node k
stores the min of original positions [n-k .. n-1]; queries walk UP from the
reversed index of ``l`` collecting suffix mins (stopping at aligned nodes that
fit inside [l, r], scanning partial spans directly); updates recompute every
covered node from the shadow. O(log^2 n) per update — honest about the cost min
pays where sum gets O(log n) for free.

Public surface:

  - RangeMinFenwick(n): ``update(i, value)`` (point assign), ``query_min(l, r)``
    inclusive range min, ``build(values)`` classmethod, ``__len__``
  - range_min_naive(values, l, r): O(r-l+1) slice-min reference

Time O(log^2 n) per update, O(log n + span) per query. Space O(n).
"""

from __future__ import annotations

import math

__all__ = ["RangeMinFenwick", "range_min_naive"]


class RangeMinFenwick:
    """Suffix-min Fenwick tree over a reversed array — range min in O(log n).

    Tree node k (1-based, reversed indexing) covers original positions
    [n-k .. n-1] (a suffix). Query [l, r]: walk up from the reversed index of
    l; nodes whose span fits inside [l, r] contribute their stored min, and the
    one partial node is scanned directly against the shadow. Update: recompute
    every node covering position i from the shadow array.
    """

    def __init__(self, n: int):
        self._n = n
        self._tree = [math.inf] * (n + 1)   # inf = "no element covered yet"
        self._shadow = [math.inf] * n       # raw values, for path repair

    @classmethod
    def build(cls, values: list[float]) -> "RangeMinFenwick":
        """Build from a list in O(n log^2 n) (point updates)."""
        t = cls(len(values))
        for i, v in enumerate(values):
            t.update(i, v)
        return t

    def update(self, i: int, value: float) -> None:
        """Point-assign original position ``i`` to ``value``. O(log^2 n)."""
        if not 0 <= i < self._n:
            raise IndexError(f"position {i} out of range [0, {self._n})")
        self._shadow[i] = value
        # Min-Fenwick can't "un-min" a node on increase, so recompute every node
        # whose covered range contains i from the shadow array.
        k = self._n - i                     # 1-based reversed index of position i
        while k <= self._n:
            lo = self._n - k                # first original position node k covers
            span = k & -k
            best = math.inf
            for pos in range(lo, min(lo + span, self._n)):
                if self._shadow[pos] < best:
                    best = self._shadow[pos]
            self._tree[k] = best
            k += k & -k

    def query_min(self, l: int, r: int) -> float:
        """Min over inclusive range [l, r]. O(log n) plus one partial-span scan."""
        if not 0 <= l <= r < self._n:
            raise ValueError(f"bad range [{l}, {r}] for n={self._n}")
        rev_hi = self._n - 1 - l            # reversed index of original l
        best = math.inf
        k = rev_hi + 1
        while k > 0:
            lo = self._n - k                # span start in original coords
            hi = lo + (k & -k) - 1          # span end in original coords
            if lo >= l and hi <= r:
                # Fully inside [l, r]: the node's stored min is valid.
                if self._tree[k] < best:
                    best = self._tree[k]
            elif lo <= r < hi or lo >= l:
                # Partial overlap with [l, r] (or the topmost node overshooting r):
                # scan its in-range part directly against the shadow.
                for pos in range(max(lo, l), min(hi, r) + 1):
                    if self._shadow[pos] < best:
                        best = self._shadow[pos]
            k -= k & -k
        return best

    def __len__(self) -> int:
        return self._n


def range_min_naive(values: list[float], l: int, r: int) -> float:
    """Reference: slice min over [l, r]. O(r - l + 1)."""
    return min(values[l : r + 1])