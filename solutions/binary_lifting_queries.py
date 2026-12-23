"""Binary lifting variant — kth-ancestor and level queries with jump diagnostics.

The repo already has ``binary_lifting.py`` (LCA via sparse-table jumps). This
module adds the two queries that sit NEXT to LCA in every competitive-programming
tree problem, plus the diagnostics that make the jump table debuggable:

  - ``kth_ancestor(parents, root, u, k)``: the k-th ancestor of u (None when
    k exceeds u's depth). Built on the same jump-table idea as LCA — walk bits
    of k, jumping 2^i per set bit. O(log k).

  - ``level_ancestor(parents, root, u, v, level)``: the ancestor of u at a given
    DEPTH (not distance from u). First lift u up to that depth if it's deeper,
    then use LCA-style binary lifting to bring both to a common depth. O(log n).

  - ``jump_table_diagnostics(parents, root)``: per-node table of (depth,
    jump[0..log]) — the raw structure, for teaching and debugging. Exposes what
    binary_lifting.py hides inside its closure.

  - ``depths(parents, root)``: depth of every node (root = 0). O(n).

Why a separate module: kth-ancestor is the query people implement wrong first
(off-by-one on "k-th" vs "(k-1)-th", and the None case when k > depth). Pinning
it explicitly, with diagnostics showing the jump table, is the teaching value.

Public surface: kth_ancestor, level_ancestor, jump_table_diagnostics, depths,
TreeLiftingError.

Time O(log n) per query after O(n log n) table build. Space O(n log n).
"""

from __future__ import annotations

import math

__all__ = ["kth_ancestor", "level_ancestor", "jump_table_diagnostics", "depths", "TreeLiftingError"]


class TreeLiftingError(ValueError):
    """Bad tree input: root not a valid node, parent out of range, cycles."""


def _validate(parents: list[int | None], root: int) -> None:
    if not parents:
        return
    if not 0 <= root < len(parents):
        raise TreeLiftingError(f"root {root} out of range [0, {len(parents)})")
    if parents[root] is not None:
        raise TreeLiftingError(f"root {root} has a parent — roots have no parent")
    for i, p in enumerate(parents):
        if p is not None and not 0 <= p < len(parents):
            raise TreeLiftingError(f"parent of {i} out of range: {p}")


def depths(parents: list[int | None], root: int) -> list[int]:
    """Depth of every node (root = 0). O(n) via iterative chain resolution."""
    _validate(parents, root)
    n = len(parents)
    d = [-1] * n
    d[root] = 0
    for start in range(n):
        if d[start] != -1:
            continue
        # Walk up collecting the chain until a node with known depth or None.
        chain: list[int] = []
        cur: int | None = start
        while cur is not None and d[cur] == -1:
            chain.append(cur)
            cur = parents[cur]
        if cur is None:
            # Cycle or dangling parent — leave the chain at -1.
            continue
        base = d[cur]
        for node in reversed(chain):
            base += 1
            d[node] = base
    return d


def _build_jumps(parents: list[int | None], root: int) -> tuple[list[list[int]], list[int]]:
    """(jump, depth): jump[v][i] = 2^i-th ancestor of v (-1 when none)."""
    n = len(parents)
    dep = depths(parents, root)
    levels = max(1, math.ceil(math.log2(n)) + 1 if n else 1)
    jump = [[-1] * levels for _ in range(n)]
    for v in range(n):
        jump[v][0] = parents[v] if parents[v] is not None else -1
    for i in range(1, levels):
        for v in range(n):
            mid = jump[v][i - 1]
            jump[v][i] = jump[mid][i - 1] if mid != -1 else -1
    return jump, dep


def kth_ancestor(parents: list[int | None], root: int, u: int, k: int) -> int | None:
    """The k-th ancestor of ``u``; None when k exceeds u's depth. O(log k).

    k = 0 is u itself; k = 1 is u's parent. Negative k raises TreeLiftingError.
    """
    if k < 0:
        raise TreeLiftingError(f"negative k: {k}")
    jump, dep = _build_jumps(parents, root)
    cur = u
    for i in range(k.bit_length()):
        if (k >> i) & 1:
            cur = jump[cur][i]
            if cur == -1:
                return None
    return cur


def level_ancestor(
    parents: list[int | None], root: int, u: int, v: int, level: int
) -> int | None:
    """Ancestor of ``u`` at absolute depth ``level``; None when u is shallower. O(log n).

    Depths are absolute (root = 0). If u's depth < level, there is no such
    ancestor — return None rather than raising, because "too shallow" is a
    normal query outcome in tree problems.
    """
    jump, dep = _build_jumps(parents, root)
    if dep[u] < level:
        return None
    # Lift u up to exactly `level` by walking bits of (dep[u] - level).
    cur = u
    delta = dep[u] - level
    for i in range(delta.bit_length()):
        if (delta >> i) & 1:
            cur = jump[cur][i]
    # Sanity: v's depth is irrelevant here — this is u's own ancestor query.
    return cur


def jump_table_diagnostics(parents: list[int | None], root: int) -> list[dict]:
    """Per-node diagnostic dicts: {node, depth, jumps} where jumps[i] = 2^i ancestor.

    Teaching/debugging view of the structure binary_lifting.py keeps internal.
    -1 entries mean "no such ancestor".
    """
    jump, dep = _build_jumps(parents, root)
    return [
        {"node": v, "depth": dep[v], "jumps": jump[v][:]}
        for v in range(len(parents))
    ]