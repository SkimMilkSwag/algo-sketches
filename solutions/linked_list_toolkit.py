"""Linked list toolkit — singly-linked with reverse, middle, cycle detection, merge.

The classic pointer-manipulation set, on a hand-rolled ``Node`` so every step
is visible (no ``collections.deque`` hiding the pointers):

  - ``build(values)``: values -> head of a singly-linked list. O(n).
  - ``to_list(head)``: head -> values. O(n). The test workhorse.
  - ``reverse(head)``: iterative reversal via three pointers (prev/cur/next).
    O(n). THE interview staple — the off-by-one that loses the tail is pinned.
  - ``middle(head)``: slow/fast pointer walk; fast reaches the end while slow
    reaches the middle. For even lengths, returns the SECOND middle (pinned —
    the convention choice matters and tests lock it). O(n).
  - ``has_cycle(head)``: Floyd's tortoise-and-hare. Two pointers at different
    speeds; if they meet, there's a cycle. O(n) time, O(1) space — the only
    constant-space cycle test.
  - ``merge_two(a, b)``: merge two SORTED lists into one sorted list by splicing
    nodes (no allocation — pointer surgery). O(n+m).
  - ``nth_from_end(head, n)``: two-pointer gap technique — advance one pointer
    n steps, then move both until the leader hits the end; the trailer is the
    answer. O(length). Raises ValueError when n exceeds the length.

Why a separate module: these are the operations where "just use a list" hides
the lesson. Reverse-in-place, Floyd's meeting proof, and the gap technique all
depend on pointer discipline that a Python list obscures.

Public surface: Node, build, to_list, reverse, middle, has_cycle, merge_two,
nth_from_end, LinkedListError.

Time/space as noted per function. All O(n) time unless stated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

__all__ = ["Node", "build", "to_list", "reverse", "middle", "has_cycle", "merge_two", "nth_from_end", "LinkedListError"]

T = TypeVar("T")


class LinkedListError(ValueError):
    """Bad input: n beyond list length, negative n, etc."""


@dataclass
class Node(Generic[T]):
    """One linked-list cell: a value and an optional next pointer."""

    value: T
    next: "Node[T] | None" = None


def build(values: list[T]) -> Node[T] | None:
    """Values -> head of a singly-linked list. O(n)."""
    head: Node[T] | None = None
    for v in reversed(values):
        head = Node(v, head)
    return head


def to_list(head: Node[T] | None) -> list[T]:
    """Head -> values (walk order). O(n)."""
    out: list[T] = []
    cur = head
    while cur is not None:
        out.append(cur.value)
        cur = cur.next
    return out


def reverse(head: Node[T] | None) -> Node[T] | None:
    """Iterative in-place reversal via prev/cur/next pointers. O(n), O(1) space.

    The classic three-pointer dance: at each step, save cur.next BEFORE
    overwriting it, point cur.next at prev, then advance all three. The bug
    this pins: forgetting to save next loses the tail of the list.
    """
    prev: Node[T] | None = None
    cur = head
    while cur is not None:
        nxt = cur.next          # save BEFORE overwriting
        cur.next = prev         # reverse the pointer
        prev = cur              # advance prev
        cur = nxt               # advance cur
    return prev


def middle(head: Node[T] | None) -> T | None:
    """Slow/fast walk: returns the middle VALUE. For even lengths, the SECOND
    middle (the loop runs while fast AND fast.next exist, so slow lands one
    node past the first-middle for even lists). O(n).

    Even-length convention pinned by tests: middle([1,2,3,4]) == 3, not 2.
    """
    if head is None:
        return None
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next            # one step
        fast = fast.next.next       # two steps (fast may become None)
    return slow.value


def has_cycle(head: Node[T] | None) -> bool:
    """Floyd's tortoise-and-hare: two pointers, different speeds. O(n), O(1) space.

    If a cycle exists, the fast pointer eventually laps the slow one and they
    meet. If not, fast reaches None first. The ONLY constant-space cycle test —
    a set-based version is O(n) space.
    """
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next                    # one step
        fast = fast.next.next               # two steps
        if slow is fast:
            return True                     # they met -> cycle
    return False


def merge_two(a: Node[T] | None, b: Node[T] | None) -> Node[T] | None:
    """Merge two SORTED lists by splicing nodes (pointer surgery, no allocation).

    O(n+m). The result reuses the input nodes — neither list is copied. Ties
    take from ``a`` first (stable merge), pinned by tests.
    """
    dummy = Node(None)                      # sentinel head simplifies the loop
    tail = dummy
    while a is not None and b is not None:
        if a.value <= b.value:              # <= keeps the merge stable
            tail.next = a
            a = a.next
        else:
            tail.next = b
            b = b.next
        tail = tail.next
    tail.next = a if a is not None else b   # attach the remainder
    return dummy.next


def nth_from_end(head: Node[T] | None, n: int) -> T:
    """Two-pointer gap technique: the n-th node from the end (0-indexed). O(length).

    Advance a leader n steps; move leader and trailer together until the leader
    hits the end — the trailer sits on the answer. Raises ValueError when n
    exceeds the list length (including negative n).
    """
    if n < 0:
        raise LinkedListError(f"negative n: {n}")
    leader = head
    for _ in range(n):
        if leader is None:
            raise LinkedListError(f"n={n} beyond list length")
        leader = leader.next
    trailer = head
    # Move both until the LEADER is on the last node — then the trailer sits
    # exactly n steps behind it, i.e. on the n-th from the end.
    while leader is not None and leader.next is not None:
        leader = leader.next
        trailer = trailer.next              # type: ignore[union-attr]
    if trailer is None:
        raise LinkedListError("empty list")
    return trailer.value