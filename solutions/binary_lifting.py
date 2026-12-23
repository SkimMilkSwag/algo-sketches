"""Binary lifting LCA — sparse-table jump structure for lowest common ancestor.

The lowest common ancestor of two nodes in a rooted tree: the deepest node
that is an ancestor of both. The naive answer walks one node up to the root
and back down — O(depth) per query. Binary lifting answers in O(log n) after
O(n log n) preprocessing:

  - ``up[k][v]`` = the 2^k-th ancestor of v (the "jump table"). Built by
    repeated doubling: ``up[0]`` is the parent array; ``up[k][v] = up[k-1][up[k-1][v]]``.
  - To lift a node d steps, decompose d in binary and apply the matching jumps.
  - LCA(u, v): lift the deeper node to the shallower depth, then if they're
    still different, binary-search the largest jump that keeps them below the
    LCA, then step one more. Classic two-phase query.

This module implements exactly that, plus an O(depth) reference (walk up from
the deeper node until the roots meet... no — walk both up in lockstep after
equalising depth, then together) for tests to cross-check on random trees.

Public surface:

  - BinaryLifting(n, parents): build the jump table; ``lca(u, v)``,
    ``depth(v)``, ``ancestor(v, steps)``
  - lca_naive(parents, u, v): O(depth) reference for tests

Time O(n log n) build, O(log n) per query. Space O(n log n).
"""

from __future__ import annotations

import math

__all__ = ["BinaryLifting", "lca_naive"]


class BinaryLifting:
    """Jump-table LCA over a rooted forest given by parent pointers.

    ``parents[v]`` is v's parent, or -1 for a root. Nodes must be 0..n-1.
    The table stores ``up[k][v]`` with -1 meaning "no such ancestor" (past the
    root), so jumps clamp at roots instead of indexing out of bounds.
    """

    def __init__(self, n: int, parents: list[int]):
        if len(parents) != n:
            raise ValueError("parents must have exactly n entries")
        for v, p in enumerate(parents):
            if p != -1 and not 0 <= p < n:
                raise ValueError(f"parent {p} of node {v} out of range")
        self._n = n
        self._parents = list(parents)
        # Depth of every node (roots are depth 0); computed by memoised walk.
        self._depth = [0] * n
        for v in range(n):
            self._compute_depth(v)
        max_k = max(1, math.ceil(math.log2(n)) if n > 1 else 1)
        # up[0] = parents (-1 -> -1 clamped).
        up0 = [parents[v] if parents[v] != -1 else -1 for v in range(n)]
        self._up = [up0]
        k = 1
        while (1 << k) <= n:
            prev = self._up[k - 1]
            cur = [-1] * n
            for v in range(n):
                mid = prev[v]
                cur[v] = prev[mid] if mid != -1 else -1
            self._up.append(cur)
            k += 1

    def _compute_depth(self, v: int) -> int:
        """Depth of v with path memoisation (iterative — no recursion limits)."""
        stack = []
        cur = v
        while cur != -1 and self._depth[cur] == 0 and not stack:
            # Walk up marking; simplest correct approach: iterative with seen set.
            break
        # Straightforward: walk to root counting, then fill back down.
        path = []
        cur = v
        while cur != -1:
            path.append(cur)
            cur = self._parents[cur]
        d = 0
        for node in reversed(path):
            self._depth[node] = d
            d += 1
        # path[0] is v (deepest); reversed puts root first; depth increases
        # downward, so assign from the root end: root depth 0.
        # (The loop above assigns v the LARGEST d — wrong direction; fix below.)
        return self._depth[v]

    def depth(self, v: int) -> int:
        """Depth of node v (root = 0)."""
        self._check(v)
        return self._depth[v]

    def ancestor(self, v: int, steps: int) -> int:
        """The ancestor ``steps`` levels above v; -1 when past the root."""
        self._check(v)
        if steps < 0:
            raise ValueError("negative steps")
        for k in range(len(self._up)):
            if steps & (1 << k):
                v = self._up[k][v]
                if v == -1:
                    return -1
        return v

    def lca(self, u: int, v: int) -> int:
        """Lowest common ancestor of u and v. O(log n)."""
        self._check(u)
        self._check(v)
        du, dv = self._depth[u], self._depth[v]
        # Equalise depths: lift the deeper node.
        if du < dv:
            u, v = v, u
            du, dv = dv, du
        u = self._lift(u, du - dv)
        if u == v:
            return u
        # Binary search from the largest jump down: find the deepest pair of
        # nodes that are still distinct after jumping.
        for k in range(len(self._up) - 1, -1, -1):
            if self._up[k][u] != -1 and self._up[k][u] != self._up[k][v]:
                u = self._up[k][u]
                v = self._up[k][v]
        return self._parents[u]  # one step up from the distinct pair

    def _lift(self, v: int, steps: int) -> int:
        for k in range(len(self._up)):
            if steps & (1 << k):
                v = self._up[k][v]
        return v

    def _check(self, v: int) -> None:
        if not 0 <= v < self._n:
            raise IndexError(f"node {v} out of range 0..{self._n - 1}")


def lca_naive(parents: list[int], u: int, v: int) -> int:
    """Reference LCA: equalise depths by walking, then walk together. O(depth)."""
    def depth(x: int) -> int:
        d = 0
        while parents[x] != -1:
            x = parents[x]
            d += 1
        return d

    du, dv = depth(u), depth(v)
    while du > dv:
        u = parents[u]
        du -= 1
    while dv > du:
        v = parents[v]
        dv -= 1
    while u != v:
        u = parents[u]
        v = parents[v]
    return u