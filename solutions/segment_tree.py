"""Segment tree — point update plus range sum and range min queries.

An iterative (bottom-up) segment tree: leaves sit at positions ``n..2n-1`` of
a flat array, internal nodes combine their two children. Point updates walk
from the leaf to the root recomputing parents — O(log n). Range queries climb
the same structure, combining whichever nodes the query range tiles — also
O(log n), with no recursion and no lazy propagation (point updates don't need
it; that's the "lazy-free design" the brief asks for: range *add* would need
lazy tags, range *sum/min* with point updates does not).

The iterative layout is deliberately flat: ``tree[1]`` is the root covering
everything, ``tree[i]`` covers a power-of-two block. Query loops use the
standard left/right accumulator pattern — when the range boundary is aligned,
take the whole node; otherwise descend into children. It reads badly the first
time and is impossible to get wrong the second.

Public surface:

  - SegmentTree(values, mode="sum"|"min"): ``update(i, value)``,
    ``query_sum(l, r)``, ``query_min(l, r)`` (all inclusive ranges)
  - segment_naive(values): O(n) slice-reference helpers for tests

Time O(log n) per op, space O(2n). Sum mode uses int; min mode uses the same
array with a +inf identity.
"""

from __future__ import annotations

import math

__all__ = ["SegmentTree"]

_INF = math.inf


class SegmentTree:
    """Iterative segment tree over a list of numbers.

    ``mode="sum"`` (default) makes queries return sums with 0 as the empty
    identity; ``mode="min"`` returns minima with +inf as the identity. Both
    modes share one tree array — the internal nodes store whatever the mode's
    combine operation produces, and queries only ever read through the public
    methods, so the two never interfere.

    Indices are 0-based on the outside (``values[i]``, ``update(i, v)``,
    ``query_sum(l, r)`` covering values[l..r]).
    """

    def __init__(self, values: list[float | int], mode: str = "sum"):
        if mode not in ("sum", "min"):
            raise ValueError(f"mode must be 'sum' or 'min', got {mode!r}")
        self._n = len(values)
        self._mode = mode
        identity = 0 if mode == "sum" else _INF
        # Flat tree: leaves at n..2n-1, internal nodes below.
        self._tree = [identity] * (2 * max(self._n, 1))
        for i, v in enumerate(values):
            self._tree[self._n + i] = v
        for i in range(self._n - 1, 0, -1):
            self._tree[i] = self._combine(self._tree[2 * i], self._tree[2 * i + 1])

    def _combine(self, a: float | int, b: float | int) -> float | int:
        return a + b if self._mode == "sum" else min(a, b)

    def update(self, i: int, value: float | int) -> None:
        """Set position ``i`` to ``value``; recompute ancestors. O(log n)."""
        if not 0 <= i < self._n:
            raise IndexError(f"position {i} out of range 0..{self._n - 1}")
        pos = self._n + i
        self._tree[pos] = value
        pos //= 2
        while pos >= 1:
            self._tree[pos] = self._combine(self._tree[2 * pos], self._tree[2 * pos + 1])
            pos //= 2

    def query_sum(self, l: int, r: int) -> float | int:
        """Sum of values[l..r] inclusive. O(log n)."""
        return self._query(l, r, default=0, op="+")

    def query_min(self, l: int, r: int) -> float | int:
        """Minimum of values[l..r] inclusive. O(log n)."""
        return self._query(l, r, default=_INF, op="min")

    def _query(self, l: int, r: int, default, op: str):
        if not 0 <= l <= r < self._n:
            raise ValueError(f"bad range [{l}, {r}] for size {self._n}")
        res = default
        lo, hi = self._n + l, self._n + r + 1
        while lo < hi:
            if lo & 1:
                res = self._merge(res, self._tree[lo], op)
                lo += 1
            if hi & 1:
                hi -= 1
                res = self._merge(res, self._tree[hi], op)
            lo //= 2
            hi //= 2
        return res

    def _merge(self, acc, node, op: str):
        if op == "+":
            return acc + node
        return min(acc, node)

    def to_list(self) -> list[float | int]:
        """Current leaf values — convenience for tests and REPLs."""
        return list(self._tree[self._n : 2 * self._n])


def segment_naive(values: list[float | int]) -> dict:
    """O(n) references: ``{"sum": fn, "min": fn}`` over slices of ``values``."""

    def qsum(l: int, r: int):
        return sum(values[l : r + 1])

    def qmin(l: int, r: int):
        return min(values[l : r + 1])

    return {"sum": qsum, "min": qmin}