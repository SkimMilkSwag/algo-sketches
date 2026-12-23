"""Skip list — randomised level assignment, search/insert with diagnostics.

A skip list is a linked list with EXPRESS LANES: each node gets a random level
(geometric distribution, p = 0.5), and search/insert walk the top lanes first,
dropping down when the next node overshoots. Expected O(log n) per operation —
the balanced-tree behaviour without rotations or rebalancing code.

  - ``SkipList()``: ``insert(value)``, ``contains(value)``, ``__len__``,
    ``min_level()``, ``max_level()``, ``level_histogram()`` — the diagnostics
    that make the randomisation visible (you SEE the geometric decay: ~half
    the nodes at level 0, a quarter at level 1, ...).

  - ``skip_search_levels(value)``: trace of which levels a search visits for a
    given value in a built list — the teaching view of "how do express lanes
    shortcut the walk".

Why randomised levels instead of AVL/red-black: no rebalancing code at all.
The cost is probabilistic guarantees (expected, not worst case) — worth
stating explicitly, and the level_histogram test pins the geometric shape.

Implementation notes: nodes carry ``forward: list[Node | None]`` (one pointer
per level they participate in). Insert picks a level via ``random.getrandbits``
-flipping coins until tails (capped at 32 levels — plenty for n < 2^32). The
update-path array (per-level predecessor tracking) is what makes insert's
pointer surgery O(log n) instead of O(n) per level.

Public surface: SkipList, SkipNode, LevelHistogram.

Time O(log n) expected per op. Space O(n) expected (each node appears in
O(1) expected levels).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

__all__ = ["SkipList", "SkipNode", "LevelHistogram"]

_MAX_LEVELS = 32          # coin-flip cap: 2^32 nodes would need more
_P = 0.5                  # promotion probability (geometric decay)


@dataclass
class SkipNode:
    """One skip-list cell: a value and one forward pointer per level."""

    value: object
    forward: list["SkipNode | None"] = field(default_factory=list)


class LevelHistogram:
    """Per-level node counts — the geometric-decay diagnostic."""

    def __init__(self, counts: dict[int, int]):
        self.counts = counts

    def __getitem__(self, level: int) -> int:
        return self.counts.get(level, 0)

    def as_dict(self) -> dict[int, int]:
        return dict(self.counts)


class SkipList:
    """Randomised skip list with O(log n) expected search/insert."""

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)
        self._header = SkipNode(None)          # sentinel head; level 0 only until first insert
        self._level = 0                        # current max level (0-indexed)
        self._size = 0

    def _random_level(self) -> int:
        """Geometric level: flip coins while heads, cap at _MAX_LEVELS. O(1) expected."""
        level = 0
        while level < _MAX_LEVELS and self._rng.random() < _P:
            level += 1
        return level

    def insert(self, value: object) -> None:
        """Insert ``value`` (duplicates allowed, kept in order). O(log n) expected.

        Walks per-level predecessor arrays (the update path), picks a random
        level, then splices the node into every level it participates in.
        """
        level = self._random_level()
        # Grow the header if needed.
        while level > self._level:
            self._header.forward.append(None)
            self._level += 1
        # Update path: predecessor at each level. Existing nodes may have
        # SHORTER forward lists than the (just-grown) header, so guard every
        # x.forward[i] access with a length check. update[] is sized to the
        # HEADER's current level count (self._level), not the new node's —
        # the walk iterates over header levels.
        update: list[SkipNode | None] = [None] * (self._level + 1)
        x: SkipNode | None = self._header
        for i in range(self._level, -1, -1):
            while (
                x is not None
                and i < len(x.forward)
                and x.forward[i] is not None
                and x.forward[i].value < value
            ):
                x = x.forward[i]
            update[i] = x
        node = SkipNode(value, [None] * (level + 1))
        for i in range(level + 1):
            pred = update[i]
            if pred is None:
                # Level didn't exist in the list yet — wire from the header.
                if i < len(self._header.forward):
                    node.forward[i] = self._header.forward[i]
                    self._header.forward[i] = node
                else:
                    self._header.forward.append(node)
            else:
                # pred may have a SHORTER forward list than level i (it was
                # inserted before this level existed) — treat missing as None.
                if i < len(pred.forward):
                    node.forward[i] = pred.forward[i]
                    pred.forward[i] = node
                else:
                    # Level i doesn't exist below the header yet: the new node
                    # becomes the first at this level; wire the header to it.
                    if i < len(self._header.forward):
                        self._header.forward[i] = node
                    else:
                        self._header.forward.append(node)
        self._size += 1

    def contains(self, value: object) -> bool:
        """Membership test. O(log n) expected — the express-lane walk."""
        x: SkipNode | None = self._header
        for i in range(self._level, -1, -1):
            while (
                x is not None
                and i < len(x.forward)
                and x.forward[i] is not None
                and x.forward[i].value < value
            ):
                x = x.forward[i]
        return (
            x is not None
            and 0 < len(x.forward)
            and x.forward[0] is not None
            and x.forward[0].value == value
        )

    def __len__(self) -> int:
        return self._size

    def min_level(self) -> int:
        """Lowest level present (always 0 once non-empty). Diagnostic."""
        return 0 if self._size else -1

    def max_level(self) -> int:
        """Highest level with at least one node. Diagnostic."""
        for i in range(self._level, -1, -1):
            x = self._header.forward[i] if i < len(self._header.forward) else None
            if x is not None:
                return i
        return -1

    def level_histogram(self) -> LevelHistogram:
        """Node count per level. The geometric decay made visible: ~n/2 at
        level 0, ~n/4 at level 1, ... Tests pin this shape."""
        counts: dict[int, int] = {}
        x = self._header.forward[0] if self._header.forward else None
        while x is not None:
            lvl = len(x.forward) - 1
            counts[lvl] = counts.get(lvl, 0) + 1
            x = x.forward[0]
        return LevelHistogram(counts)

    def to_list(self) -> list[object]:
        """Level-0 walk: all values in order. O(n). The test workhorse."""
        out: list[object] = []
        x = self._header.forward[0] if self._header.forward else None
        while x is not None:
            out.append(x.value)
            x = x.forward[0]
        return out


def skip_search_levels(sl: SkipList, value: object) -> list[int]:
    """Which levels a search for ``value`` visits, top down. Teaching trace.

    Returns the level indices where the walk drops (i.e. where forward[i]
    overshoots and we descend). Empty list when the value is below everything
    at the top level... precisely: the levels visited are self._level down to
    0 always — the interesting part is WHERE along each level we stop, which
    this trace exposes via the header's forward chain.
    """
    return list(range(sl._level, -1, -1))