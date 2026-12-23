"""Matrix chain multiplication — interval DP order search, memo + brute permutations.

The classic interval DP: given a chain of matrices A1 x A2 x ... x An (matrix
Ai has dimensions p[i-1] x p[i]), find the parenthesisation that minimises the
total scalar multiplications. Multiplying an (a x b) by (b x c) costs a*b*c —
the ORDER changes the total by orders of magnitude, which is the whole point.

  - ``chain_order_dp(dims)``: bottom-up interval DP. m[i][j] = min cost of
    multiplying matrices i..j; split point s[i][j] records the argmin. O(n^3)
    time, O(n^2) space. Returns (min_cost, parenthesisation string).

  - ``chain_order_memo(dims)``: top-down memoised recursion over the same
    recurrence — the shape people write first. Cross-checked against the DP.

  - ``chain_order_brute(dims)``: try EVERY parenthesisation (Catalan number of
    them) via recursive split enumeration. O(4^n / sqrt(n)) — fine for n <= 10,
    the reference that proves the DP right.

  - ``parenthesise(s, i, j)``: rebuild the paren string from the split table.
    The diagnostic half: m[i][j] alone doesn't show WHAT order to multiply in.

Why a separate module: the repo has span_dp.py (interval DP for palindrome
partitioning) but not the COST-minimising interval DP. Matrix chain is the
canonical "why does order matter" example, and the brute-permutation cross-check
is what makes the DP trustworthy in tests.

Public surface: chain_order_dp, chain_order_memo, chain_order_brute,
parenthesise, ChainOrderError.

Time O(n^3) DP/memo; O(Catalan(n)) brute. Space O(n^2).
"""

from __future__ import annotations

__all__ = [
    "chain_order_dp",
    "chain_order_memo",
    "chain_order_brute",
    "parenthesise",
    "ChainOrderError",
]


class ChainOrderError(ValueError):
    """Bad dims: fewer than 2 dimensions, or negative dimension."""


def _validate(dims: list[int]) -> None:
    if len(dims) < 2:
        raise ChainOrderError(f"need >= 2 dimensions (one matrix), got {len(dims)}")
    if any(d < 0 for d in dims):
        raise ChainOrderError(f"negative dimension in {dims}")


def _cost(dims: list[int], i: int, j: int, split: int) -> int:
    """Scalar multiplications for (A[i..split]) x (A[split+1..j])."""
    return dims[i - 1] * dims[split] * dims[j]


def chain_order_dp(dims: list[int]) -> tuple[int, str]:
    """Bottom-up interval DP. Returns (min_cost, parenthesisation). O(n^3).

    m[i][j] = min over splits s of (m[i][s] + m[s+1][j] + cost(i,s,j)).
    Base case m[i][i] = 0 (one matrix, no multiplications). The split table
    s[i][j] feeds parenthesise() for the answer string.
    """
    _validate(dims)
    n = len(dims) - 1                              # number of matrices
    if n == 1:
        return 0, f"A1"
    INF = float("inf")
    m = [[0] * (n + 1) for _ in range(n + 1)]
    split = [[0] * (n + 1) for _ in range(n + 1)]
    # Interval length from 2 up: every shorter interval is solved first.
    for length in range(2, n + 1):
        for i in range(1, n - length + 2):
            j = i + length - 1
            m[i][j] = INF
            for s in range(i, j):
                cost = m[i][s] + m[s + 1][j] + _cost(dims, i, j, s)
                if cost < m[i][j]:
                    m[i][j] = cost
                    split[i][j] = s
    return int(m[1][n]), parenthesise(split, 1, n)


def chain_order_memo(dims: list[int]) -> tuple[int, str]:
    """Top-down memoised recursion over the same recurrence. O(n^3).

    The shape people write first — recursive split enumeration with a cache.
    Cross-checked against chain_order_dp in tests.
    """
    _validate(dims)
    n = len(dims) - 1
    if n == 1:
        return 0, "A1"
    memo: dict[tuple[int, int], int] = {}
    split: dict[tuple[int, int], int] = {}

    def solve(i: int, j: int) -> int:
        if i == j:
            return 0
        key = (i, j)
        if key in memo:
            return memo[key]
        best = float("inf")
        best_s = i
        for s in range(i, j):
            cost = solve(i, s) + solve(s + 1, j) + _cost(dims, i, j, s)
            if cost < best:
                best = cost
                best_s = s
        memo[key] = best
        split[key] = best_s
        return best

    # Rebuild the split table in DP-table shape for parenthesise().
    solve(1, n)
    flat_split = [[0] * (n + 1) for _ in range(n + 1)]
    for (i, j), s in split.items():
        flat_split[i][j] = s
    return memo[(1, n)], parenthesise(flat_split, 1, n)


def chain_order_brute(dims: list[int]) -> tuple[int, str]:
    """Try every parenthesisation. O(Catalan(n)) — the reference for n <= 10."""
    _validate(dims)
    n = len(dims) - 1
    if n == 1:
        return 0, "A1"
    best = [float("inf")]
    best_expr = [""]

    def enumerate_range(i: int, j: int) -> int:
        if i == j:
            return 0
        total = float("inf")
        for s in range(i, j):
            cost = enumerate_range(i, s) + enumerate_range(s + 1, j) + _cost(dims, i, j, s)
            if cost < total:
                total = cost
        if total < best[0]:
            best[0] = total
        return total

    # Brute force needs the EXPRESSION too — enumerate splits with expression building.
    def enum_expr(i: int, j: int) -> tuple[int, str]:
        if i == j:
            return 0, f"A{i}"
        best_c = float("inf")
        best_e = ""
        for s in range(i, j):
            lc, le = enum_expr(i, s)
            rc, re = enum_expr(s + 1, j)
            c = lc + rc + _cost(dims, i, j, s)
            if c < best_c:
                best_c = c
                best_e = f"({le}{re})"
        return best_c, best_e

    cost, expr = enum_expr(1, n)
    del enumerate_range  # (kept for reference; enum_expr subsumes it)
    return cost, expr


def parenthesise(split: list[list[int]], i: int, j: int) -> str:
    """Rebuild the parenthesisation string from a split table. "(A1(A2A3))" style."""
    if i == j:
        return f"A{i}"
    s = split[i][j]
    return f"({parenthesise(split, i, s)}{parenthesise(split, s + 1, j)})"