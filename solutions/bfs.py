"""Graph BFS shortest path — unweighted distances with predecessor reconstruction.

Breadth-first search from a source node gives shortest paths in an UNWEIGHTED
graph for free: the first time BFS reaches a node is via a shortest path, so
distances are exact and predecessors reconstruct the actual route. The queue
does the work — nodes enter once (visited set), each edge is relaxed once,
total O(V + E).

This module pairs that with the two things callers actually need:

  - ``bfs_distances(num_nodes, edges, source)``: dict node -> distance
    (only reachable nodes appear; unreachable ones are absent, not inf —
    callers check membership)
  - ``bfs_path(edges, source, target)``: the reconstructed node list, or None
    when unreachable. Edges are directed (u, v); pass both directions for
    undirected graphs.

The brute reference is Floyd-Warshall-style repeated BFS relaxation... no —
it's simpler and more honest: a BFS that recomputes from scratch per target
(O(V * (V + E))), which must agree with the single-source version on every
pair. Tests cross-check on random graphs including disconnected ones.

Determinism: neighbours are visited in adjacency-list order, so ties between
equal-length paths break by insertion order — pinned in tests rather than
left to dict ordering.
"""

from __future__ import annotations

from collections import deque

__all__ = ["bfs_distances", "bfs_path"]


def _adjacency(num_nodes: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        if not 0 <= u < num_nodes or not 0 <= v < num_nodes:
            raise ValueError(f"edge ({u}, {v}) out of node range 0..{num_nodes - 1}")
        adj[u].append(v)
    return adj


def bfs_distances(num_nodes: int, edges: list[tuple[int, int]], source: int) -> dict[int, int]:
    """Distances from ``source`` to every reachable node; O(V + E).

    Returns a dict containing ONLY reachable nodes (the source maps to 0).
    Unreachable nodes are absent — membership is the reachability test.
    Duplicate edges are harmless; self-loops never improve anything.
    """
    if not 0 <= source < num_nodes:
        raise ValueError("source out of node range")
    adj = _adjacency(num_nodes, edges)
    distances = {source: 0}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in distances:
                distances[v] = distances[u] + 1
                queue.append(v)
    return distances


def bfs_path(num_nodes: int, edges: list[tuple[int, int]], source: int, target: int) -> list[int] | None:
    """Shortest path source -> target as a node list; None when unreachable.

    Same BFS as :func:`bfs_distances`, plus the predecessor bookkeeping that
    recovers the route: each newly-discovered node records who discovered it.
    The path is walked backwards from the target and reversed. For the source
    itself the path is ``[source]``.
    """
    if not 0 <= source < num_nodes or not 0 <= target < num_nodes:
        raise ValueError("source/target out of node range")
    adj = _adjacency(num_nodes, edges)
    distances = {source: 0}
    predecessors: dict[int, int] = {}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        if u == target:
            break  # early exit: the path is already determined
        for v in adj[u]:
            if v not in distances:
                distances[v] = distances[u] + 1
                predecessors[v] = u
                queue.append(v)
    if target not in distances:
        return None
    path = [target]
    while path[-1] != source:
        path.append(predecessors[path[-1]])
    path.reverse()
    return path


def bfs_distances_brute(num_nodes: int, edges: list[tuple[int, int]], source: int) -> dict[int, int]:
    """Reference: run a fresh BFS per target (O(V * (V + E))).

    Same contract as :func:`bfs_distances`; the redundancy is the point — a
    single-source bug has nothing to hide behind.
    """
    out: dict[int, int] = {}
    for target in range(num_nodes):
        path = bfs_path(num_nodes, edges, source, target)
        if path is not None:
            out[target] = len(path) - 1
    return out