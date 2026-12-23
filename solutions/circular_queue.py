"""Circular-buffer queue — deque with wraparound, O(1) amortized ops.

A fixed-capacity ring buffer: ``head`` and ``tail`` indices into a preallocated
list, advancing modulo capacity. Enqueue/dequeue are O(1) amortized (the buffer
never moves elements — only indices wrap), which is the whole point versus
``collections.deque`` for teaching purposes: you SEE the wraparound.

Capacity policy: when full, enqueue raises QueueFullError (fixed-buffer
semantics — the classic "bounded blocking queue" without the threads). Grow-on-
demand is a one-line variant noted in the docstring.

Public surface:

  - CircularQueue(capacity): ``enqueue(x)``, ``dequeue()``, ``peek()``,
    ``__len__``, ``is_full``, ``is_empty``, ``tolist()`` (head-to-tail order)
  - QueueFullError, QueueEmptyError

Wraparound is where naive implementations break: enqueue fills [0..cap), then
dequeue moves head past the end, then enqueue writes at index 0 again while
tail is still mid-buffer. Tests pin exactly that sequence.

Time O(1) amortized per op. Space O(capacity).
"""

from __future__ import annotations

__all__ = ["CircularQueue", "QueueFullError", "QueueEmptyError"]


class QueueFullError(RuntimeError):
    """Enqueue on a full fixed-capacity buffer."""


class QueueEmptyError(RuntimeError):
    """Dequeue/peek on an empty buffer."""


class CircularQueue:
    """Ring-buffer queue. ``capacity`` slots; enqueue raises when full."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._cap = capacity
        self._buf: list[object | None] = [None] * capacity
        self._head = 0          # next dequeue slot
        self._tail = 0          # next enqueue slot
        self._count = 0

    def enqueue(self, x: object) -> None:
        """Append ``x`` at the tail. O(1). Raises QueueFullError when full."""
        if self._count == self._cap:
            raise QueueFullError(f"queue full (capacity {self._cap})")
        self._buf[self._tail] = x
        self._tail = (self._tail + 1) % self._cap
        self._count += 1

    def dequeue(self) -> object:
        """Remove and return the head element. O(1). Raises QueueEmptyError."""
        if self._count == 0:
            raise QueueEmptyError("queue empty")
        x = self._buf[self._head]
        self._buf[self._head] = None      # drop the reference (GC hygiene)
        self._head = (self._head + 1) % self._cap
        self._count -= 1
        return x

    def peek(self) -> object:
        """Head element without removing. O(1). Raises QueueEmptyError."""
        if self._count == 0:
            raise QueueEmptyError("queue empty")
        return self._buf[self._head]

    def __len__(self) -> int:
        return self._count

    @property
    def is_full(self) -> bool:
        return self._count == self._cap

    @property
    def is_empty(self) -> bool:
        return self._count == 0

    def tolist(self) -> list[object]:
        """Elements head-to-tail (dequeue order). O(n)."""
        out = []
        i = self._head
        for _ in range(self._count):
            out.append(self._buf[i])
            i = (i + 1) % self._cap
        return out