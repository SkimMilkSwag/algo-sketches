"""Interval DP template — generic span-DP runner applied to polygon partitioning.

A large family of problems share one shape: the answer for a SPAN [i..j] is
built from answers for smaller spans, combined with an operator that depends
on the split point. Matrix chain multiplication, polygon triangulation, burst
balloons, optimal BST — all the same skeleton:

    dp[i][j] = best over k in (i..j-1) of combine(dp[i][k], dp[k+1][j], cost(i,k,j))

This module factors that skeleton out once:

  - ``span_dp(n, base_cost, combine)``: runs the interval DP over spans of
    increasing length and returns ``(table, table[0][n-1])``. ``base_cost(i, j)``
    is the cost of treating span [i..j] as one piece; ``combine(left, right,
    split_cost)`` merges two sub-span answers across a split. Short spans are
    processed first so every sub-span is final before it is used.

  - ``polygon_partition(points)``: minimum-cost triangulation of a convex
    polygon — the canonical instantiation. Triangle cost = sum of its three
    side lengths. A bespoke loop (not span_dp) because the triangle cost needs
    the split point, which span_dp's combine signature doesn't carry; the
    docstring says so explicitly.

  - ``catalan_triangulations(points)``: brute reference enumerating every
    triangulation recursively (Catalan(n-2) of them) and taking the min cost —
    the honest cross-check for n <= 8.

Why template it? Because getting the span-length ordering right, the split
loop bounds, and the base case all correct is fiddly — once here, every
future interval problem is a two-line instantiation.
"""

from __future__ import annotations

from typing import Callable

__all__ = ["span_dp", "polygon_partition", "catalan_triangulations"]


def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def span_dp(
    n: int,
    base_cost: Callable[[int, int], float],
    combine: Callable[[float, float, float], float],
) -> tuple[list[list[float]], float]:
    """Generic interval DP. Returns ``(table, table[0][n-1])``.

    ``base_cost(i, j)``: cost of span [i..j] treated as one piece (no split).
    ``combine(left_ans, right_ans, split_cost)``: how a split merges the two
    sub-answers — the caller closes over whatever the problem needs.

    Spans are processed shortest-first so every sub-span is final before use.
    n <= 0 gives ``([], inf)``; n == 1 gives the single-cell table.
    """
    if n <= 0:
        return [], float("inf")
    if n == 1:
        return [[base_cost(0, 0)]], base_cost(0, 0)
    table = [[0.0] * n for _ in range(n)]
    for i in range(n):
        table[i][i] = base_cost(i, i)
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            best = base_cost(i, j)  # candidate: no split at all
            for k in range(i, j):
                candidate = combine(table[i][k], table[k + 1][j], base_cost(i, j))
                if candidate < best:
                    best = candidate
            table[i][j] = best
    return table, table[0][n - 1]


def polygon_partition(points: list[tuple[float, float]]) -> float:
    """Minimum total edge cost of triangulating a convex polygon. O(n^3).

    ``points`` are the polygon vertices in order (convex). Triangle cost is
    the sum of its three side lengths. Returns inf for polygons with fewer
    than 3 vertices. This is the canonical interval-DP instantiation: each
    span [i..j] is a sub-polygon; splitting at k adds triangle (i, k+1, j)
    plus the two sub-polygon answers.
    """
    n = len(points)
    if n < 3:
        return float("inf")

    def tri_cost(i: int, k: int, j: int) -> float:
        (ax, ay), (bx, by), (cx, cy) = points[i], points[k], points[j]
        return _dist(ax, ay, bx, by) + _dist(bx, by, cx, cy) + _dist(cx, cy, ax, ay)

    table = [[float("inf")] * n for _ in range(n)]
    for i in range(n):
        table[i][i] = 0.0
    for i in range(n - 1):
        table[i][i + 1] = 0.0  # degenerate 2-vertex span: nothing to triangulate
    for length in range(3, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            if j - i + 1 == 3:
                table[i][j] = tri_cost(i, i + 1, j)
                continue
            best = float("inf")
            for m in range(i + 1, j):  # middle vertex of the fan triangle (i, m, j)
                candidate = table[i][m] + table[m][j] + tri_cost(i, m, j)
                if candidate < best:
                    best = candidate
            table[i][j] = best
    return table[0][n - 1]


def catalan_triangulations(points: list[tuple[float, float]]) -> float:
    """Brute reference: recursively enumerate triangulations, take the min. O(Catalan) * n.

    An n-gon has Catalan(n-2) triangulations; for n <= 8 that's at most 429.
    Each is enumerated as "pick a split k, cost = triangle(i,k,j) + sub-polygon
    costs"; the minimum over all choices is the answer. Exponential on purpose
    so the DP has something honest to be caught against.
    """
    n = len(points)
    if n < 3:
        return float("inf")

    def tri_cost(i: int, k: int, j: int) -> float:
        (ax, ay), (bx, by), (cx, cy) = points[i], points[k], points[j]
        return _dist(ax, ay, bx, by) + _dist(bx, by, cx, cy) + _dist(cx, cy, ax, ay)

    def sub_cost(i: int, j: int) -> float:
        """Min triangulation cost of sub-polygon points[i..j] — brute."""
        if j - i + 1 == 3:
            return tri_cost(i, i + 1, j)
        if j - i + 1 == 2:
            return 0.0  # degenerate "polygon": two vertices, nothing to triangulate
        best = float("inf")
        for k in range(i + 1, j):  # triangle (i, k, j); sub-polygons (i..k), (k..j)
            cand = tri_cost(i, k, j) + sub_cost(i, k) + sub_cost(k, j)
            if cand < best:
                best = cand
        return best

    return sub_cost(0, n - 1)