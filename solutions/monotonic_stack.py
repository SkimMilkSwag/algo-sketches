"""Monotonic stack — next-greater-element and the daily-temperatures pattern.

The "next greater element" problem (LeetCode 503/496/739 family): for each
position, find the next element strictly greater than it (or -1 / None when
there is none). The naive answer scans forward from every position — O(n^2).
The monotonic stack does it in O(n) with one pass:

  - Keep a stack of INDICES whose answers are not yet known, in decreasing
    value order (a "monotonic" stack — hence the name).
  - At each new element, pop every index whose value is <= the new one: those
    positions have now found their next-greater element (the current index),
    so record it and move on.
  - Push the current index. Leftovers at the end have no greater element.

Each index is pushed and popped exactly once — amortised O(1) per element,
O(n) total. The same skeleton solves "daily temperatures" (wait days),
"trapping rain water" boundaries, and "largest rectangle in histogram" with
only the comparison direction and the recorded payload changing.

Public surface:

  - next_greater(nums): list of indices (or -1) of the next strictly greater
    element for each position
  - next_greater_values(nums): the VALUES instead of indices (None when none)
  - wait_days(temps): daily-temperatures variant — days until a warmer day
  - next_greater_brute(nums): O(n^2) reference for tests

Time O(n), space O(n).
"""

from __future__ import annotations

__all__ = ["next_greater", "next_greater_values", "wait_days", "next_greater_brute"]


def next_greater(nums: list[int]) -> list[int]:
    """Index of the next strictly greater element for each position; -1 if none.

    Monotonic-stack sweep: the stack holds indices in decreasing value order.
    A new element pops (and answers) every index <= it, then pushes itself.
    Strictly-greater semantics mean equal values do NOT answer each other —
    pin that in tests, it's where off-by-one comparisons hide.
    """
    result = [-1] * len(nums)
    stack: list[int] = []  # indices, decreasing values top-to-bottom
    for i, x in enumerate(nums):
        while stack and nums[stack[-1]] < x:
            result[stack.pop()] = i
        stack.append(i)
    return result


def next_greater_values(nums: list[int]) -> list[int | None]:
    """The greater VALUES (None when no greater element exists)."""
    idx = next_greater(nums)
    return [nums[i] if i != -1 else None for i in idx]


def wait_days(temps: list[int]) -> list[int]:
    """Daily temperatures: how many days until a strictly warmer day (0 if none).

    Same sweep as :func:`next_greater`, recording the distance instead of the
    index — the canonical instantiation of the pattern.
    """
    idx = next_greater(temps)
    return [(i - pos) if i != -1 else 0 for pos, i in enumerate(idx)]


def next_greater_brute(nums: list[int]) -> list[int]:
    """O(n^2) reference: scan forward from every position."""
    result = []
    for i, x in enumerate(nums):
        found = -1
        for j in range(i + 1, len(nums)):
            if nums[j] > x:
                found = j
                break
        result.append(found)
    return result