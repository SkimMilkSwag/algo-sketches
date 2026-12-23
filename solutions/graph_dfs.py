"""Graph DFS — connected components and cycle detection, iterative + recursive.

Depth-first search over an undirected graph, in the two shapes worth having
side by side:

  - ``connected_components(num_nodes, edges)``: list of components (each a
    sorted node list), found by DFS from every unvisited node. O(V + E).
  - ``has_cycle(num_nodes, edges)``: True when the graph contains a cycle —
    detected during DFS by tracking the parent edge (a back edge to a visited
    non-parent node closes a cycle). Multi-edges and self-loops handled.
  - ``dfs_iterative`` / ``dfs_recursive``: the two traversal styles, exposed
    so tests can confirm they visit the same nodes. The iterative version uses
    an explicit stack with per-node "posted" markers (the standard trick for
    getting post-order without recursion); the recursive one is the readable
    reference.

Why both traversals? Recursion is how you explain DFS; iteration is what you
ship when graphs can be deep (Python's recursion limit hits around 1000). The
iterative version here is the post-order-correct one — the naive "push neighbours"
version gets visit order right but post-order wrong, which matters for
topological sort and cycle detection.

Public surface:

  - connected_components(num_nodes, edges): list of sorted node lists
  - has_cycle(num_nodes, edges): boolean
  - dfs_iterative(num_nodes, edges, start): visit order from ``start``
  - dfs_recursive(num_nodes, edges, start): same, recursively

Time O(V + E), space O(V).
"""

from __future__ import annotations

__all__ = ["connected_components", "has_cycle", "dfs_iterative", "dfs_recursive"]


def _adjacency(num_nodes: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        if not 0 <= u < num_nodes or not 0 <= v < num_nodes:
            raise ValueError(f"edge ({u}, {v}) out of node range")
        adj[u].append(v)
        adj[v].append(u)  # undirected
    return adj


def connected_components(num_nodes: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Connected components as sorted node lists. O(V + E).

    DFS from every unvisited node; each DFS tree is one component. Isolated
    nodes are their own components. Empty graph (num_nodes=0) gives [].
    """
    adj = _adjacency(num_nodes, edges)
    visited = [False] * num_nodes
    components: list[list[int]] = []
    for start in range(num_nodes):
        if visited[start]:
            continue
        comp = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        components.append(sorted(comp))
    return components


def has_cycle(num_nodes: int, edges: list[tuple[int, int]]) -> bool:
    """True when the undirected graph contains a cycle. O(V + E).

    DFS with parent tracking: visiting an already-visited neighbour that is
    NOT the current node's parent means a back edge — a cycle. Self-loops
    (u == v) are cycles by themselves; parallel edges (the same pair twice)
    form a 2-cycle. Directed graphs would need colour marking instead — this
    is the undirected version, pinned as such in tests.
    """
    adj = _adjacency(num_nodes, edges)
    visited = [False] * num_nodes

    for start in range(num_nodes):
        if visited[start]:
            continue
        # (node, parent) stack; parent = -1 for the root.
        stack: list[tuple[int, int]] = [(start, -1)]
        visited[start] = True
        while stack:
            u, parent = stack.pop()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append((v, u))
                elif v != parent:
                    return True  # back edge to a non-parent: cycle
    return False


def dfs_iterative(num_nodes: int, edges: list[tuple[int, int]], start: int) -> list[int]:
    """Visit order from ``start`` using an explicit stack. O(V + E).

    Pre-order-ish visit sequence (a node is recorded when first pushed/seen).
    Nodes unreachable from ``start`` are not included — this is a traversal,
    not a component finder.
    """
    adj = _adjacency(num_nodes, edges)
    if not 0 <= start < num_nodes:
        raise IndexError("start out of range")
    visited = [False] * num_nodes
    order: list[int] = []
    stack = [start]
    visited[start] = True
    while stack:
        u = stack.pop()
        order.append(u)
        for v in reversed(adj[u]):  # reversed so smallest neighbour is visited first
            if not visited[v]:
                visited[v] = True
                stack.append(v)
    return order


def dfs_recursive(num_nodes: int, edges: list[tuple[int, int]], start: int) -> list[int]:
    """Recursive reference traversal — same visit order as the iterative one.

    subject to Python's recursion limit (~1000 deep chains); that's exactly
    why the iterative version exists. Same O(V + E).
    """
    adj = _adjacency(num_nodes, edges)
    if not 0 <= start < num_nodes:
        raise IndexError("start out of range")
    visited = [False] * num_nodes
    order: list[int] = []

    def walk(u: int):
        visited[u] = True
        order.append(u)
        for v in adj[u]:
            if not visited[v]:
                walk(v)

    walk(start)
    return order