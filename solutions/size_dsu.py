"""Union-Find with size tracking — weighted union by size, component census.

The repo already has ``union_find.py`` (path compression + union by RANK) and
``rollback_dsu.py`` (undo log). This module adds the third weighting: union by
SIZE (component membership count), plus the census diagnostics that make size
weighting interesting — "how big is each component, right now" is a question
rank-weighted DSUs don't answer directly.

  - ``SizeDSU(n)``: ``find(x)``, ``union(a, b) -> bool``, ``connected(a, b)``,
    ``size_of(x)``, ``largest_component()``, ``component_census()``. Union by
    size attaches the smaller root under the larger (ties: b under a); path
    compression on find keeps it near-O(1) amortised. ``size_of`` is O(1) after
    find — the size lives on the root.

  - ``component_census() -> dict[int, int]``: {root: size} for every component.
    The diagnostic that distinguishes size-weighting from rank-weighting: sizes
    are REAL membership counts; ranks are height bounds. Tests pin both.

  - ``largest_component() -> int``: the biggest component's size. O(n) scan —
    fine for diagnostics, not for hot paths.

Why a separate module: rank vs size is a real trade (rank gives better find
bounds; size gives you membership counts for free), and the census is the
question engineers actually ask ("how many connected nodes?"). The rollback
module covers undo; this one covers counting.

Public surface: SizeDSU, SizeError.

Time O(alpha(n)) amortised per op. Space O(n).
"""

from __future__ import annotations

__all__ = ["SizeDSU", "SizeError"]


class SizeError(ValueError):
    """Bad input: negative n or out-of-range element."""


class SizeDSU:
    """Union-find weighted by SIZE, with component census diagnostics."""

    def __init__(self, n: int):
        if n < 0:
            raise SizeError(f"negative n: {n}")
        self._parent = list(range(n))
        self._size = [1] * n          # membership count, valid on roots only
        self._components = n

    def find(self, x: int) -> int:
        """Root of x's set, with path compression. O(alpha(n)) amortised."""
        if not 0 <= x < len(self._parent):
            raise SizeError(f"element {x} out of range [0, {len(self._parent)})")
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        # Compress: point every node on the path straight at the root.
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        """Union by SIZE: smaller root attaches under larger (ties: b under a).

        Returns True when two different sets merged. The size of the winning
        root grows by the loser's size — that's the membership count size_of()
        reads.
        """
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._size[ra] < self._size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        self._components -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        """True when a and b share a root. O(alpha(n))."""
        return self.find(a) == self.find(b)

    def size_of(self, x: int) -> int:
        """Membership count of x's component (including x). O(alpha(n))."""
        return self._size[self.find(x)]

    def largest_component(self) -> int:
        """Size of the biggest component. O(n) scan — diagnostic use."""
        if not self._parent:
            return 0
        best = 0
        for x in range(len(self._parent)):
            if self.find(x) == x:
                best = max(best, self._size[x])
        return best

    def component_census(self) -> dict[int, int]:
        """{root: size} for every component. The size-weighting diagnostic."""
        census: dict[int, int] = {}
        for x in range(len(self._parent)):
            r = self.find(x)
            if r == x:
                census[r] = self._size[x]
        return census

    def component_count(self) -> int:
        """Number of disjoint sets. O(1)."""
        return self._components