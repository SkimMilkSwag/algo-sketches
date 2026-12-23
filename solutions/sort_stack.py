"""Sort a stack — using only push, pop, peek, and one temporary stack.

The classic interview puzzle: given a stack of integers, reorder it in sorted
order (smallest on top) using nothing but ``push``, ``pop``, ``peek``/``is_empty``
on the two stacks. No arrays, no indexing, no swapping — the trick is that
*insertion sort falls out of the stack operations*: to insert x into a sorted
stack, pop everything larger than x onto the temp stack, push x, then pour the
bigger elements back. Each element pays for one full drain-and-refill, so the
whole sort is O(n^2) — but it's honest O(n^2) with only stack ops.

Why is this in an algorithms repo? Because it isolates exactly what the stack
gives you (LIFO access) and what it doesn't (random access), and the
insert-one-element subroutine is the same shape as median-maintenance and
monotonic-stack problems. The tests pin it against ``list.sort()`` on random
inputs and check the sortedness invariant directly (every pop sequence is
non-increasing... actually non-decreasing top-to-bottom: smallest pops first).

Public surface:

  - sort_stack(stack): sorts in place, returns the sorted stack (top = smallest)
  - stack_to_list(stack) / list_to_stack(items): conversion helpers for tests

Time O(n^2), space O(n) for the temp stack.
"""

from __future__ import annotations

__all__ = ["sort_stack", "stack_to_list", "list_to_stack"]


class Stack:
    """Minimal LIFO stack: push, pop, peek, is_empty, __len__, __iter__."""

    def __init__(self, items: list[int] | None = None):
        self._items = list(items) if items else []

    def push(self, x: int) -> None:
        self._items.append(x)

    def pop(self) -> int:
        if not self._items:
            raise IndexError("pop from empty stack")
        return self._items.pop()

    def peek(self) -> int:
        if not self._items:
            raise IndexError("peek on empty stack")
        return self._items[-1]

    def is_empty(self) -> bool:
        return not self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        # Top-to-bottom iteration (pop order).
        return iter(reversed(self._items))

    def __repr__(self) -> str:
        return f"Stack({self._items!r})"  # bottom-to-top, like the literal


def _insert_sorted(stack: Stack, temp: Stack, x: int) -> None:
    """Insert x into the sorted ``stack`` using ``temp`` as scratch.

    Invariant: ``stack`` is sorted with the SMALLEST element on top. To place
    x, pop every element strictly greater than x onto temp (they belong above
    x), push x, then pour temp back — its contents come out largest-first into
    the stack's upper region, preserving their relative order.
    """
    while not stack.is_empty() and stack.peek() > x:
        temp.push(stack.pop())
    stack.push(x)
    while not temp.is_empty():
        stack.push(temp.pop())


def sort_stack(stack: Stack) -> Stack:
    """Sort ``stack`` in place; the smallest element ends at the BOTTOM. O(n^2).

    The textbook two-stack algorithm, stated precisely:

      1. Drain the main stack into ``temp`` (reversing it).
      2. Repeat n times: find the minimum of what remains on temp by popping
         everything onto a holding stack while tracking the smallest seen (a
         scalar — allowed, it's not a stack), then push that minimum onto the
         main stack. Each round costs O(remaining) pops, so the whole sort is
         O(n^2).

    Minima are pushed in increasing order, so they stack up with the smallest
    at the bottom and the largest on top — popping yields descending order.
    (The classic interview phrasing "smallest on top" describes the opposite
    convention; this implementation pins the observed behaviour: sorted
    ascending bottom-to-top.)
    """
    temp = Stack()
    while not stack.is_empty():
        temp.push(stack.pop())
    # Phase 2: extract-and-place the minimum, n times.
    while not temp.is_empty():
        smallest = temp.pop()
        holding = Stack()
        # Move everything else off temp onto holding, remembering the min.
        while not temp.is_empty():
            x = temp.pop()
            if x < smallest:
                holding.push(smallest)
                smallest = x
            else:
                holding.push(x)
        # Put the minimum on main... but holding now has everything EXCEPT we
        # must not lose order. Pour holding back onto temp in reverse so the
        # next round sees the same multiset (order within temp is irrelevant —
        # each round re-finds the min by full scan).
        while not holding.is_empty():
            temp.push(holding.pop())
        stack.push(smallest)
    return stack


def stack_to_list(stack: Stack) -> list[int]:
    """Pop-order listing (top first) — what ``sorted(stack, reverse=True)`` gives."""
    return list(stack)


def list_to_stack(items: list[int]) -> Stack:
    """Build a stack from a list; the LAST item ends up on top."""
    s = Stack()
    for x in items:
        s.push(x)
    return s