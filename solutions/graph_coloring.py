"""Graph coloring — greedy and backtracking colorers with lower-bound checks.

Two colorers for the same problem (assign colors to vertices so no two adjacent
vertices share one), because they answer different questions:

  - ``greedy_color(n, edges)``: process vertices in degree-descending order,
    give each the smallest color unused by its neighbours. O(V log V + E). Fast,
    never optimal — but its count is an UPPER bound on the chromatic number,
    and on sparse graphs it's usually within one of optimal.

  - ``backtrack_color(n, edges)``: exhaustive backtracking with symmetry breaking
    (vertex i may only use colors 1..max_used+1, never a "new" color beyond the
    first unused one). Exact chromatic number for small graphs; the symmetry
    break is what keeps n=12ish tractable.

  - ``chromatic_lower_bound(n, edges)``: clique-based lower bound — find a
    maximal clique greedily (degree order), its size is a lower bound on colors
    needed. Combined with greedy's upper bound, random graphs get bracketed:
    lower <= chi <= greedy_count.

  - ``is_proper(coloring, edges)``: validity check any colorer's output must pass.

The cross-check pattern in tests: greedy output is always proper; backtracking
output is always proper AND its count <= greedy's; on small random graphs the
backtracking count equals the clique lower bound often enough to catch
regressions in both directions.

Public surface: greedy_color, backtrack_color, chromatic_lower_bound, is_proper,
ColoringError. Colors are ints starting at 0.

Time: greedy O(V log V + E); backtracking worst case exponential (symmetry-broken).
Space O(V + E).
"""

from __future__ import annotations

__all__ = ["greedy_color", "backtrack_color", "chromatic_lower_bound", "is_proper", "ColoringError"]


class ColoringError(ValueError):
    """Bad input: negative n, out-of-range edge endpoints."""


def _adj(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    if n < 0:
        raise ColoringError(f"negative vertex count {n}")
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ColoringError(f"edge ({u}, {v}) out of range [0, {n})")
        adj[u].append(v)
        adj[v].append(u)
    return adj


def greedy_color(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Greedy coloring in degree-descending order. Returns per-vertex color (0-based).

    Each vertex takes the smallest color not used by any neighbour. Upper bound
    on the chromatic number; always produces a proper coloring.
    """
    adj = _adj(n, edges)
    order = sorted(range(n), key=lambda v: -len(adj[v]))   # degree descending
    colors = [-1] * n
    for v in order:
        used = {colors[u] for u in adj[v] if colors[u] != -1}
        c = 0
        while c in used:
            c += 1
        colors[v] = c
    return colors


def backtrack_color(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Exact chromatic-number coloring via symmetry-broken backtracking.

    Vertex i may use colors 0..(max_used_so_far + 1): a brand-new color is only
    ever introduced as the NEXT unused one, which kills the k! symmetric
    permutations of the same coloring. Exponential worst case, but fine to
    ~n=15 on sparse graphs.
    """
    adj = _adj(n, edges)
    if n == 0:
        return []
    colors = [-1] * n
    best_count = [n + 1]           # sentinel: worse than any real count
    best_colors: list[int] = [-1] * n

    def bt(v: int, max_used: int) -> None:
        if v == n:
            used = max(colors) + 1
            if used < best_count[0]:
                best_count[0] = used
                best_colors[:] = colors[:]
            return
        limit = max_used + 2   # allow one new color beyond what's used
        for c in range(limit):
            if any(colors[u] == c for u in adj[v]):
                continue
            colors[v] = c
            bt(v + 1, max(max_used, c))
            colors[v] = -1

    bt(0, -1)
    return best_colors[:]


def chromatic_lower_bound(n: int, edges: list[tuple[int, int]]) -> int:
    """Clique-based lower bound: size of a greedily-found maximal clique.

    A clique of size k needs k colors, so chi >= this bound. Greedy clique
    search in degree order — not maximum-clique exact, but a decent bound.
    """
    adj = _adj(n, edges)
    if n == 0:
        return 0
    order = sorted(range(n), key=lambda v: -len(adj[v]))
    best_clique = 0
    clique: list[int] = []
    for v in order:
        # v joins the clique iff adjacent to every current member.
        if all(u in adj[v] for u in clique):
            clique.append(v)
            best_clique = max(best_clique, len(clique))
        else:
            # Try restarting the clique from v (greedy restart heuristic).
            clique = [v]
            best_clique = max(best_clique, 1)
    return best_clique


def is_proper(coloring: list[int], edges: list[tuple[int, int]]) -> bool:
    """True when no two adjacent vertices share a color."""
    for u, v in edges:
        if coloring[u] == coloring[v]:
            return False
    return True