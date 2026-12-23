"""Graph isomorphism — degree-sequence pruning plus backtracking on tiny graphs.

Two graphs are isomorphic when a relabelling of one's vertices makes the edge
sets identical. Exact checking is exponential in general; this module does it
well for TINY graphs (the size where you'd otherwise just stare at adjacency
matrices):

  - ``degree_sequence(n, edges)``: sorted degree list — the cheapest necessary
    condition. Different sequences -> definitely not isomorphic. Same sequence
    -> maybe; backtracking decides.

  - ``is_isomorphic(g1, g2)``: backtracking matcher with degree pruning. Map
    vertices of g1 to unused vertices of g2 in degree order; a candidate maps
    only if EVERY already-mapped neighbour relation is preserved (both edges
    present and both edges absent — induced subgraph isomorphism). Prunes hard
    on degree mismatches mid-search.

  - ``count_isomorphisms(g1, g2)``: how many valid mappings exist (the automorphism
    count when g1 == g2). Useful for "how symmetric is this graph" questions.

  - ``adjacency_matrix(n, edges)``: the matrix view both checkers share.

Why a separate module: the repo's topo_sort and graph_dfs handle traversal;
isomorphism is the structural-equivalence question they don't cover, and the
degree-pruning + induced-subgraph rules are exactly where naive implementations
overcount (matching edges but not non-edges).

Public surface: degree_sequence, is_isomorphic, count_isomorphisms,
adjacency_matrix, IsomorphismError.

Time O(n!) worst case, heavily pruned. Space O(n).
"""

from __future__ import annotations

__all__ = ["degree_sequence", "is_isomorphic", "count_isomorphisms", "adjacency_matrix", "IsomorphismError"]


class IsomorphismError(ValueError):
    """Bad input: negative n, out-of-range edge endpoints."""


def _validate(n: int, edges: list[tuple[int, int]]) -> None:
    if n < 0:
        raise IsomorphismError(f"negative vertex count {n}")
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise IsomorphismError(f"edge ({u}, {v}) out of range [0, {n})")


def adjacency_matrix(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """0/1 adjacency matrix. Symmetric (undirected); self-loops set M[i][i]=1."""
    _validate(n, edges)
    m = [[0] * n for _ in range(n)]
    for u, v in edges:
        m[u][v] = 1
        m[v][u] = 1
    return m


def degree_sequence(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Sorted vertex-degree list. Necessary (not sufficient) isomorphism condition."""
    _validate(n, edges)
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    return sorted(deg)


def is_isomorphic(g1: tuple[int, list[tuple[int, int]]], g2: tuple[int, list[tuple[int, int]]]) -> bool:
    """True when some relabelling maps g1's edges onto g2's (induced match).

    Both graphs are (n, edges) pairs. Degree-sequence check first; then
    backtracking in degree order with full induced-subgraph preservation
    (edges AND non-edges between mapped vertices must agree).
    """
    n1, e1 = g1
    n2, e2 = g2
    if n1 != n2:
        return False
    if degree_sequence(n1, e1) != degree_sequence(n2, e2):
        return False
    m1 = adjacency_matrix(n1, e1)
    m2 = adjacency_matrix(n2, e2)
    deg1 = [sum(row) for row in m1]
    # Map g1 vertices in descending-degree order (prunes hardest first).
    order = sorted(range(n1), key=lambda v: -deg1[v])
    mapping: dict[int, int] = {}
    used2: set[int] = set()

    def bt(idx: int) -> bool:
        if idx == len(order):
            return True
        u = order[idx]
        for w in range(n2):
            if w in used2:
                continue
            if deg1[u] != sum(m2[w]):
                continue                       # degree mismatch mid-search
            # Induced check against every already-mapped vertex.
            ok = True
            for u2, w2 in mapping.items():
                if m1[u][u2] != m2[w][w2]:
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = w
            used2.add(w)
            if bt(idx + 1):
                return True
            del mapping[u]
            used2.discard(w)
        return False

    return bt(0)


def count_isomorphisms(g1: tuple[int, list[tuple[int, int]]], g2: tuple[int, list[tuple[int, int]]]) -> int:
    """Number of valid mappings g1 -> g2 (automorphism count when g1 == g2)."""
    n1, e1 = g1
    n2, e2 = g2
    if n1 != n2 or degree_sequence(n1, e1) != degree_sequence(n2, e2):
        return 0
    m1 = adjacency_matrix(n1, e1)
    m2 = adjacency_matrix(n2, e2)
    deg1 = [sum(row) for row in m1]
    order = sorted(range(n1), key=lambda v: -deg1[v])
    count = 0
    mapping: dict[int, int] = {}
    used2: set[int] = set()

    def bt(idx: int) -> None:
        nonlocal count
        if idx == len(order):
            count += 1
            return
        u = order[idx]
        for w in range(n2):
            if w in used2 or deg1[u] != sum(m2[w]):
                continue
            if any(m1[u][u2] != m2[w][w2] for u2, w2 in mapping.items()):
                continue
            mapping[u] = w
            used2.add(w)
            bt(idx + 1)
            del mapping[u]
            used2.discard(w)

    bt(0)
    return count