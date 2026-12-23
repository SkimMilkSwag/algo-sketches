"""2D Fenwick tree — rectangle sum queries over a matrix with point updates.

The 1D Fenwick tree answers prefix sums in O(log n); stacking the same trick
in two dimensions gives a tree of trees: ``tree[i][j]`` stores the sum of the
rectangle from (i - lowbit(i) + 1, j - lowbit(j) + 1) up to (i, j). Updates
and queries then walk both axes by lowbit steps — O(log m * log n) per
operation instead of the O(m * n) a naive prefix-sum matrix would cost per
update.

The rectangle-sum identity is inclusion-exclusion over four prefix corners:
``sum(r1..r2, c1..c2) = P(r2,c2) - P(r1-1,c2) - P(r2,c1-1) + P(r1-1,c1-1)``,
where P is the 2D prefix sum. Each P is itself four tree walks, so a query is
a constant number of O(log m log n) traversals.

Public surface:

  - Matrix2DFenwick(rows, cols): matrix of zeros; ``update(r, c, delta)``,
    ``prefix_sum(r, c)``, ``rectangle_sum(r1, c1, r2, c2)`` (all inclusive)
  - rectangle_brute(matrix, r1, c1, r2, c2): O(area) reference for tests

Time O(log m * log n) per op, space O(m * n). Exact integer arithmetic.
"""

from __future__ import annotations

__all__ = ["Matrix2DFenwick"]


class Matrix2DFenwick:
    """2D binary indexed tree over a ``rows x cols`` integer matrix.

    Indices are 0-based on the outside, 1-based inside (same convention as
    the 1D Fenwick tree — ``tree[0][*]`` and ``tree[*][0]`` stay unused so
    the lowbit arithmetic works). Negative deltas undo updates; the structure
    stores signed sums.
    """

    def __init__(self, rows: int, cols: int):
        if rows < 0 or cols < 0:
            raise ValueError("dimensions must be >= 0")
        self._rows = rows
        self._cols = cols
        self._tree = [[0] * (cols + 1) for _ in range(rows + 1)]

    def __len__(self) -> int:
        return self._rows

    def update(self, r: int, c: int, delta: int) -> None:
        """Add ``delta`` to cell (r, c). O(log rows * log cols)."""
        if not 0 <= r < self._rows or not 0 <= c < self._cols:
            raise IndexError(f"cell ({r}, {c}) out of range")
        i = r + 1
        while i <= self._rows:
            row = self._tree[i]
            j = c + 1
            while j <= self._cols:
                row[j] += delta
                j += j & -j
            i += i & -i

    def prefix_sum(self, r: int, c: int) -> int:
        """Sum of the rectangle (0,0)..(r,c) inclusive. O(log rows * log cols)."""
        if not 0 <= r < self._rows or not 0 <= c < self._cols:
            raise IndexError(f"cell ({r}, {c}) out of range")
        total = 0
        i = r + 1
        while i > 0:
            row = self._tree[i]
            j = c + 1
            while j > 0:
                total += row[j]
                j -= j & -j
            i -= i & -i
        return total

    def rectangle_sum(self, r1: int, c1: int, r2: int, c2: int) -> int:
        """Sum of rows r1..r2, columns c1..c2 (all inclusive). O(log m log n).

        Inclusion-exclusion over the four prefix corners; out-of-order or
        out-of-range bounds raise ValueError / IndexError respectively.
        """
        if not 0 <= r1 <= r2 < self._rows or not 0 <= c1 <= c2 < self._cols:
            raise ValueError(f"bad rectangle ({r1},{c1})..({r2},{c2})")
        top_left = self.prefix_sum(r1 - 1, c1 - 1) if r1 > 0 and c1 > 0 else 0
        top_right = self.prefix_sum(r1 - 1, c2) if r1 > 0 else 0
        bottom_left = self.prefix_sum(r2, c1 - 1) if c1 > 0 else 0
        return (
            self.prefix_sum(r2, c2)
            - top_right
            - bottom_left
            + top_left
        )


def rectangle_brute(matrix: list[list[int]], r1: int, c1: int, r2: int, c2: int) -> int:
    """O(area) reference: sum every cell in the rectangle directly."""
    total = 0
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            total += matrix[r][c]
    return total