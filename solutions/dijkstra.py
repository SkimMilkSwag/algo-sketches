"""Dijkstra shortest path — heap-based O(E log V) with predecessor reconstruction.

Given a directed weighted graph on nodes 0..num_nodes-1, find the minimum-cost
path from ``source`` to every reachable node. The classic priority-queue
algorithm: push (distance, node) pairs onto a min-heap, always expand the
closest unexpanded node, relax its outgoing edges, and record predecessors so
any destination's full path can be walked backwards afterwards.

Why a heap instead of Bellman-Ford? Dijkstra is faster on non-negative graphs
(O(E log V) vs O(V*E)), but it *requires* non-negative weights — a negative
edge can make an already-finalised distance improvable, which the "skip stale
heap entries" trick does not catch. That's exactly what the Bellman-Ford
cross-check below pins: on graphs with negative edges the two agree only when
no negative cycle exists, and tests verify both directions.

Public surface:

  - dijkstra(num_nodes, edges, source): (distances, predecessors) dicts;
    unreachable nodes get ``inf`` distance and no predecessor entry
  - shortest_path(predecessors, target): the reconstructed node list, or None
  - bellman_ford(num_nodes, edges, source): reference that tolerates negative
    weights (raises on negative cycles)

Time O(E log V), space O(V). Weights must be non-negative for dijkstra.
"""

from __future__ import annotations

import heapq
import math

__all__ = ["dijkstra", "shortest_path", "bellman_ford"]


def _adjacency(num_nodes: int, edges: list[tuple[int, int, float]]) -> list[list[tuple[int, float]]]:
    """Build the adjacency list; edges are (u, v, weight) directed."""
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    for u, v, w in edges:
        if not 0 <= u < num_nodes or not 0 <= v < num_nodes:
            raise ValueError(f"edge ({u}, {v}) out of node range 0..{num_nodes - 1}")
        adj[u].append((v, w))
    return adj


def dijkstra(
    num_nodes: int, edges: list[tuple[int, int, float]], source: int
) -> tuple[dict[int, float], dict[int, int]]:
    """Shortest distances from ``source`` plus the predecessor map.

    Returns ``(distances, predecessors)`` where ``distances[v]`` is the minimum
    cost source->v (``math.inf`` when unreachable — every node in range has an
    entry) and ``predecessors[v]`` is the node before v on some shortest path
    (absent for the source itself and for unreachable nodes). Weights must be
    non-negative; a negative edge is not detected here — :func:`bellman_ford`
    is the cross-check for that case.

    Stale heap entries (a node popped with a distance worse than its recorded
    best) are skipped, which is what makes the "mark finalised on first pop"
    pattern correct without an explicit visited set.
    """
    if not 0 <= source < num_nodes:
        raise ValueError("source out of node range")
    adj = _adjacency(num_nodes, edges)

    distances: dict[int, float] = {source: 0.0}
    predecessors: dict[int, int] = {}
    heap: list[tuple[float, int]] = [(0.0, source)]
    while heap:
        dist, u = heapq.heappop(heap)
        if dist > distances.get(u, math.inf):
            continue  # stale entry: a better distance was already settled
        for v, w in adj[u]:
            nd = dist + w
            if nd < distances.get(v, math.inf):
                distances[v] = nd
                predecessors[v] = u
                heapq.heappush(heap, (nd, v))
    # Fill in unreachable nodes so every node in range has an entry.
    for node in range(num_nodes):
        distances.setdefault(node, math.inf)
    return distances, predecessors


def shortest_path(predecessors: dict[int, int], target: int) -> list[int] | None:
    """Walk the predecessor chain back to the source; None if unreachable.

    ``predecessors`` comes from :func:`dijkstra` (or any other solver that
    records one predecessor per settled node). The result is ordered source
    first, target last; a target with no predecessor entry and not equal to
    the source means "unreachable".
    """
    if target not in predecessors:
        # Either the source itself or unreachable — caller distinguishes by
        # checking whether the target has any distance at all.
        return None
    path = [target]
    while path[-1] in predecessors:
        path.append(predecessors[path[-1]])
    path.reverse()
    return path


def bellman_ford(
    num_nodes: int, edges: list[tuple[int, int, float]], source: int
) -> dict[int, float]:
    """Reference shortest paths that tolerates negative weights.

    Relaxes every edge V-1 times (enough for any simple path), then makes one
    extra pass: if anything still improves, there is a negative cycle reachable
    from the source and we raise. O(V * E) — slower than Dijkstra, but it is
    the honest cross-check the heap version gets tested against.
    """
    if not 0 <= source < num_nodes:
        raise ValueError("source out of node range")
    distances: dict[int, float] = {source: 0.0}
    for _ in range(num_nodes - 1):
        changed = False
        for u, v, w in edges:
            if u in distances and distances[u] + w < distances.get(v, math.inf):
                distances[v] = distances[u] + w
                changed = True
        if not changed:
            break
    for u, v, w in edges:
        if u in distances and distances[u] + w < distances.get(v, math.inf) - 1e-12:
            raise ValueError("negative cycle reachable from source")
    return {node: distances.get(node, math.inf) for node in range(num_nodes)}