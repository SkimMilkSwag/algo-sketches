"""Indexed priority queue — heap with decrease-key, Dijkstra cross-checked.

The repo already has ``heap.py`` (plain heapq usage). This module adds the
structure that makes Dijkstra fast: an INDEXED binary heap. Every element has
a slot; ``decrease_key(node, new_priority)`` finds the slot in O(1) via the
index map and sifts UP — no lazy-delete duplicates piling up in the heap.

Why indexed beats lazy for this repo's purposes: lazy heaps (push a new entry,
ignore stale ones) are simpler but grow to O(E) entries and pay log E per pop.
The indexed version stays at O(V) entries with true O(log V) decrease-key —
the difference Dijkstra's textbook complexity assumes.

Public surface:

  - IndexedHeap(): ``add(node, priority)``, ``decrease_key(node, priority)``
    (raises KeyError for unknown nodes, ValueError for increases),
    ``pop_min()``, ``peek_min()``, ``__contains__``, ``__len__``, ``priority_of``
  - dijkstra_indexed(n, edges, source): shortest paths using IndexedHeap —
    cross-checked against the repo's plain-heap Dijkstra on random graphs

Time O(log V) per op. Space O(V).
"""

from __future__ import annotations

import math

__all__ = ["IndexedHeap", "dijkstra_indexed"]


class IndexedHeap:
    """Binary min-heap with O(1) node->slot mapping and true decrease-key."""

    def __init__(self):
        self._heap: list[int] = []          # slot -> node id
        self._pos: dict[int, int] = {}      # node -> slot in _heap
        self._prio: dict[int, float] = {}   # node -> current priority

    def add(self, node: int, priority: float) -> None:
        """Insert ``node`` with ``priority``. O(log V). KeyError if already present."""
        if node in self._pos:
            raise KeyError(f"node {node} already in heap")
        self._prio[node] = priority
        self._pos[node] = len(self._heap)
        self._heap.append(node)
        self._sift_up(len(self._heap) - 1)

    def decrease_key(self, node: int, priority: float) -> None:
        """Lower ``node``'s priority and sift up. O(log V).

        KeyError for unknown nodes; ValueError when the new priority is NOT
        lower (an increase needs remove+re-add — sift-down alone would be
        wrong after a raise).
        """
        if node not in self._pos:
            raise KeyError(f"node {node} not in heap")
        if priority >= self._prio[node]:
            raise ValueError(
                f"decrease_key requires a lower priority ({priority} >= {self._prio[node]})"
            )
        self._prio[node] = priority
        self._sift_up(self._pos[node])

    def pop_min(self) -> int:
        """Remove and return the minimum-priority node. O(log V). KeyError if empty."""
        if not self._heap:
            raise KeyError("heap is empty")
        top = self._heap[0]
        last = self._heap.pop()
        if self._heap:
            self._heap[0] = last
            self._pos[last] = 0
            self._sift_down(0)
        del self._pos[top]
        del self._prio[top]
        return top

    def peek_min(self) -> int:
        """Minimum-priority node without removing. KeyError if empty."""
        if not self._heap:
            raise KeyError("heap is empty")
        return self._heap[0]

    def priority_of(self, node: int) -> float:
        """Current priority of ``node``. KeyError if absent."""
        return self._prio[node]

    def __contains__(self, node: int) -> bool:
        return node in self._pos

    def __len__(self) -> int:
        return len(self._heap)

    # -- internal sift helpers (textbook binary heap) ------------------------------------------

    def _sift_up(self, i: int) -> None:
        while i > 0:
            parent = (i - 1) // 2
            if self._prio[self._heap[i]] < self._prio[self._heap[parent]]:
                self._swap(i, parent)
                i = parent
            else:
                break

    def _sift_down(self, i: int) -> None:
        n = len(self._heap)
        while True:
            smallest = i
            left = 2 * i + 1
            right = 2 * i + 2
            if left < n and self._prio[self._heap[left]] < self._prio[self._heap[smallest]]:
                smallest = left
            if right < n and self._prio[self._heap[right]] < self._prio[self._heap[smallest]]:
                smallest = right
            if smallest == i:
                break
            self._swap(i, smallest)
            i = smallest

    def _swap(self, a: int, b: int) -> None:
        self._heap[a], self._heap[b] = self._heap[b], self._heap[a]
        self._pos[self._heap[a]] = a
        self._pos[self._heap[b]] = b


def dijkstra_indexed(
    num_nodes: int, edges: list[tuple[int, int, float]], source: int
) -> dict[int, float]:
    """Shortest paths via IndexedHeap — the decrease-key Dijkstra. O((V+E) log V).

    Cross-check target for the repo's plain-heap dijkstra.py: same answers,
    fewer heap entries (no stale duplicates). Edges are DIRECTED here, matching
    dijkstra.py's convention — add both directions at the call site for
    undirected graphs.
    """
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    for u, v, w in edges:
        if not 0 <= u < num_nodes or not 0 <= v < num_nodes:
            raise ValueError(f"edge ({u}, {v}) out of node range 0..{num_nodes - 1}")
        adj[u].append((v, w))
    dist = {i: math.inf for i in range(num_nodes)}
    dist[source] = 0.0
    heap = IndexedHeap()
    for i in range(num_nodes):
        heap.add(i, dist[i])
    while len(heap):
        u = heap.pop_min()
        if dist[u] == math.inf:
            break  # remaining nodes unreachable
        for v, w in adj[u]:
            nd = dist[u] + w
            if nd < dist[v]:
                dist[v] = nd
                if v in heap:
                    heap.decrease_key(v, nd)   # true decrease-key — the indexed win
    return dist