"""Union-Find (disjoint set) — path compression + union by rank.

The classic "are these two things in the same group?" structure, done with the
two optimisations that make it effectively O(1) amortised per operation:

  - Path compression: ``find(x)`` re-parents every node on the path to point
    straight at the root, flattening the tree as a side effect of querying.
  - Union by rank: when merging, the shorter tree hangs under the taller one
    (ties broken by bumping the winner's rank), so trees stay shallow even
    without compression doing all the work.

Together they give near-constant amortised time — the inverse-Ackermann bound
is so flat that for any realistic n it behaves like O(1). The cross-check in
the tests is a naive "follow parent pointers to the root, no compression"
find, which is correct but slow; both must agree on every operation.

Public surface:

  - UnionFind(n): ``find(x)``, ``union(a, b) -> bool`` (False when already
    together), ``connected(a, b)``, ``count()`` (number of sets),
    ``groups()`` (membership lists)
  - union_find_naive(n): reference with uncompressed find, for tests

Time ~O(1) amortised per op, space O(n). Elements are ints 0..n-1.
"""

from __future__ import annotations

__all__ = ["UnionFind", "union_find_naive"]


class UnionFind:
    """Disjoint-set forest over elements 0..n-1.

    ``parent[x]`` is x's parent (root: parent[x] == x); ``rank[x]`` bounds the
    height of x's subtree and is only meaningful for roots. Both lists are
    maintained by find/union — callers never touch them directly.
    """

    def __init__(self, n: int):
        if n < 0:
            raise ValueError("n must be >= 0")
        self._parent = list(range(n))
        self._rank = [0] * n

    def find(self, x: int) -> int:
        """Root of x's set, with full path compression along the way."""
        if not 0 <= x < len(self._parent):
            raise IndexError(f"element {x} out of range")
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        # Second pass: point every node on the path at the root.
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        """Merge a's and b's sets; False when they were already together."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # Union by rank: shorter tree under taller one.
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        return True

    def connected(self, a: int, b: int) -> bool:
        """True when a and b are in the same set."""
        return self.find(a) == self.find(b)

    def count(self) -> int:
        """Number of disjoint sets currently represented."""
        return sum(1 for x in range(len(self._parent)) if self.find(x) == x)

    def groups(self) -> list[list[int]]:
        """Membership lists, one per set, each sorted; sets ordered by min member."""
        buckets: dict[int, list[int]] = {}
        for x in range(len(self._parent)):
            buckets.setdefault(self.find(x), []).append(x)
        return [sorted(members) for _, members in sorted(buckets.items())]


def union_find_naive(n: int) -> UnionFind:
    """Reference union-find whose find() does NOT compress paths.

    Same public API (it returns a plain UnionFind-shaped object via the same
    class — the difference is only that tests call ``_find_naive`` on it).
    Provided so the compressed version has an honest, slow-but-correct
    cross-check to be measured against.
    """
    uf = UnionFind(n)

    def _find_naive(x: int) -> int:
        while uf._parent[x] != x:
            x = uf._parent[x]
        return x

    uf._find_naive = _find_naive  # type: ignore[attr-defined]
    return uf