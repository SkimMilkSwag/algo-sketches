"""Disjoint-set with rollback — union by rank, no path compression, undo log.

The repo already has ``union_find.py`` (path compression + union by rank). This
module adds the variant that supports UNDO: union by rank WITHOUT path
compression, plus an explicit undo log. Why skip compression? Because
path compression writes through the whole find-chain, and undoing those writes
is fiddly; without it, every mutation is a single parent-pointer change that
the undo log can reverse exactly.

  - ``RollbackDSU(n)``: ``find(x)``, ``union(a, b) -> bool``, ``connected(a, b)``,
    ``rollback(token)``, ``snapshot() -> token``, ``component_count()``,
    ``size_of(x)``. Every union pushes (child_root, parent_root, rank_bump)
    onto the undo log; ``rollback(token)`` replays the log backwards to the
    token, restoring the exact pre-union state.

  - The offline-LCA use case this enables: process a tree's queries bottom-up,
    unioning child into parent as you climb; at each query depth, the DSU's
    components ARE the ancestor sets. Rollback lets you revisit a subtree
    without rebuilding — the "DSU on tree" pattern in miniature.

  - ``undo_log_depth(token)``: how many unions the token covers — diagnostic
    for tests watching the log grow and shrink.

Why a separate module: compressed-find DSUs are O(alpha(n)) but undo-hostile;
uncompressed ones are O(log n) per find but undo-trivial. The trade is the
lesson, and the rollback tests pin that state truly returns (component counts,
sizes, and connectivity all match the pre-union snapshot).

Public surface: RollbackDSU, UndoToken, RollbackError.

Time O(log n) per find/union (no compression), O(log n) per rollback step.
Space O(n + undo log).
"""

from __future__ import annotations

__all__ = ["RollbackDSU", "UndoToken", "RollbackError"]


class RollbackError(ValueError):
    """Bad input: out-of-range element, token before the log's start."""


class UndoToken:
    """Opaque handle into the undo log. Returned by snapshot(); consumed by rollback()."""

    __slots__ = ("depth",)

    def __init__(self, depth: int):
        self.depth = depth

    def __repr__(self) -> str:
        return f"UndoToken(depth={self.depth})"


class RollbackDSU:
    """Union-find with union by rank, NO path compression, and an undo log."""

    def __init__(self, n: int):
        if n < 0:
            raise RollbackError(f"negative n: {n}")
        self._parent = list(range(n))
        self._rank = [0] * n
        self._size = [1] * n
        self._components = n
        # Undo log entries: (child_root, parent_root, rank_was_bumped: bool).
        self._log: list[tuple[int, int, bool]] = []

    def find(self, x: int) -> int:
        """Root of x's set. O(log n) — walks up WITHOUT compressing (that's the point)."""
        if not 0 <= x < len(self._parent):
            raise RollbackError(f"element {x} out of range [0, {len(self._parent)})")
        while self._parent[x] != x:
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """Union by rank. True when two different sets merged; False when already connected.

        The merge is logged: (child_root, parent_root, bumped). Rollback reverses
        exactly these three fields — no other state changes, which is what makes
        undo exact.
        """
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # Attach the lower-rank root under the higher; ties attach b under a
        # and bump a's rank (the classic rule, pinned by tests).
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        bumped = self._rank[ra] == self._rank[rb]
        if bumped:
            self._rank[ra] += 1
        self._size[ra] += self._size[rb]
        self._components -= 1
        self._log.append((rb, ra, bumped))
        return True

    def connected(self, a: int, b: int) -> bool:
        """True when a and b share a root. O(log n)."""
        return self.find(a) == self.find(b)

    def snapshot(self) -> UndoToken:
        """Current log depth as a rollback target."""
        return UndoToken(len(self._log))

    def rollback(self, token: UndoToken) -> int:
        """Undo every union made after ``token``. Returns how many were undone.

        Replays the log backwards to token.depth, restoring parent/rank/size
        and the component count exactly. Idempotent: rolling back to the same
        token twice undoes nothing the second time.
        """
        if token.depth > len(self._log):
            raise RollbackError(f"token depth {token.depth} beyond log ({len(self._log)})")
        undone = 0
        while len(self._log) > token.depth:
            child, parent, bumped = self._log.pop()
            self._parent[child] = child          # detach
            self._size[parent] -= self._size[child]
            if bumped:
                self._rank[parent] -= 1
            self._components += 1
            undone += 1
        return undone

    def component_count(self) -> int:
        """Number of disjoint sets. O(1)."""
        return self._components

    def size_of(self, x: int) -> int:
        """Size of x's set (members including x). O(log n)."""
        return self._size[self.find(x)]

    def undo_log_depth(self, token: UndoToken | None = None) -> int:
        """Log depth at ``token`` (or now). Diagnostic for tests watching growth."""
        return token.depth if token is not None else len(self._log)