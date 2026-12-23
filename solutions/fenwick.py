"""Fenwick tree (binary indexed tree) — point update, prefix sum, range query.

A Fenwick tree stores partial sums in an array indexed by the lowbit trick:
``tree[i]`` holds the sum of a power-of-two-sized block ending at i. That
structure gives O(log n) updates and O(log n) prefix queries with no rebuilds —
the whole point versus a naive prefix-sum array, which makes updates O(n).

The index convention is 1-based internally (``tree[0]`` is unused): the
lowbit arithmetic ``i & -i`` only works cleanly when indices start at 1, and
hiding that from the public API keeps callers in 0-based land.

Public surface:

  - FenwickTree(n): tree of n zeros; ``update(i, delta)`` adds delta at
    position i (0-based); ``prefix_sum(i)`` sums positions 0..i inclusive;
    ``range_sum(l, r)`` sums l..r inclusive via two prefix queries
  - fenwick_brute(values): O(n) naive cross-check helpers for tests

Time O(log n) per operation, space O(n). Values are exact integers — no
floating point drift, which is why this beats a segment tree for pure sums.
"""

from __future__ import annotations

__all__ = ["FenwickTree"]


class FenwickTree:
    """Binary indexed tree over ``n`` integer slots (0-based positions).

    All three operations are the textbook ones:

      - ``update(i, delta)``: walk i upward by lowbit steps, adding delta to
        each covering block. O(log n).
      - ``prefix_sum(i)``: walk i downward by lowbit steps, accumulating the
        blocks that tile 0..i. O(log n).
      - ``range_sum(l, r)``: ``prefix_sum(r) - prefix_sum(l - 1)``, with the
        l == 0 edge handled (prefix of an empty range is 0). O(log n).

    Negative deltas are fine — the tree stores signed sums, so "undo an
    update" is just another update with the negated delta.
    """

    def __init__(self, n: int):
        if n < 0:
            raise ValueError("size must be >= 0")
        self._n = n
        # 1-based internal array; tree[0] unused.
        self._tree = [0] * (n + 1)

    def __len__(self) -> int:
        return self._n

    def update(self, i: int, delta: int) -> None:
        """Add ``delta`` to position ``i`` (0-based). O(log n)."""
        if not 0 <= i < self._n:
            raise IndexError(f"position {i} out of range 0..{self._n - 1}")
        j = i + 1  # shift to 1-based
        while j <= self._n:
            self._tree[j] += delta
            j += j & -j  # next covering block

    def prefix_sum(self, i: int) -> int:
        """Sum of positions 0..i inclusive. O(log n)."""
        if not 0 <= i < self._n:
            raise IndexError(f"position {i} out of range 0..{self._n - 1}")
        j = i + 1
        total = 0
        while j > 0:
            total += self._tree[j]
            j -= j & -j  # strip the lowest set bit: next block down
        return total

    def range_sum(self, l: int, r: int) -> int:
        """Sum of positions l..r inclusive. O(log n)."""
        if not 0 <= l <= r < self._n:
            raise ValueError(f"bad range {l}..{r} for size {self._n}")
        return self.prefix_sum(r) - (self.prefix_sum(l - 1) if l > 0 else 0)

    def to_list(self) -> list[int]:
        """Current values, reconstructed position by position. O(n log n).

        Convenience for tests and REPLs: each position's value is the prefix
        sum minus the previous one. Not part of the hot path — real callers
        keep their own copy of the values if they need them.
        """
        out = []
        prev = 0
        for i in range(self._n):
            cur = self.prefix_sum(i)
            out.append(cur - prev)
            prev = cur
        return out


def fenwick_naive(values: list[int]) -> list[int]:
    """O(n) reference prefix sums — the cross-check the tree gets tested against."""
    out = []
    running = 0
    for v in values:
        running += v
        out.append(running)
    return out