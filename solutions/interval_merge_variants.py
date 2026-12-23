"""Interval merge variants — sweep-line and heap-based merges.

The repo already has ``merge_intervals.py`` (sort-by-start, linear scan). This
module adds the two OTHER shapes of the same problem and cross-checks all three:

  - ``merge_sweep(intervals)``: sort by start, then walk a running "current
    interval" — extend it while the next interval overlaps or touches, emit on
    break. The classic O(n log n) sweep; identical output to the linear scan
    but written as an explicit state machine (useful when intervals carry
    payloads).

  - ``merge_heap(intervals)``: heap-driven merge for STREAMING inputs — push
    all intervals keyed by start, pop in order, keep the top of the heap as
    the current interval, extend-or-emit. Same result, but the heap form is
    what you want when intervals arrive over time and you can't sort first.

  - ``merge_reference(intervals)``: the naive O(n^2) "does this interval touch
    any merged one" version — small-input truth for random cross-checks.

Touching counts as merging here ([1,3] + [3,5] -> [1,5]) — pinned explicitly,
because half-open vs closed conventions are where these variants disagree.

Public surface: merge_sweep, merge_heap, merge_reference; all take/return
list[tuple[int, int]] of inclusive intervals.

Time O(n log n) for sweep and heap; O(n^2) reference. Space O(n).
"""

from __future__ import annotations

import heapq

__all__ = ["merge_sweep", "merge_heap", "merge_reference"]


def merge_sweep(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sweep-line merge: sort by start, extend the current interval while overlapping. O(n log n).

    Touching intervals ([1,3] and [3,5]) merge — closed-interval convention.
    """
    if not intervals:
        return []
    ordered = sorted(intervals)
    out: list[tuple[int, int]] = []
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_end:            # overlap OR touch -> extend
            cur_end = max(cur_end, end)
        else:
            out.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    out.append((cur_start, cur_end))
    return out


def merge_heap(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Heap-driven merge for streaming inputs. Same output as merge_sweep. O(n log n).

    Pushes everything keyed by start; the heap top is always the next interval
    to consider, so this form survives an input that never ends (you can emit
    merged intervals as they close instead of collecting them all first).
    """
    if not intervals:
        return []
    heap: list[tuple[int, int]] = sorted(intervals)
    heapq.heapify(heap)
    out: list[tuple[int, int]] = []
    cur_start, cur_end = heapq.heappop(heap)
    while heap:
        start, end = heapq.heappop(heap)
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            out.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    out.append((cur_start, cur_end))
    return out


def merge_reference(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Naive truth: for each interval, extend any merged block it touches. O(n^2)."""
    out: list[list[int]] = []
    for start, end in sorted(intervals):
        placed = False
        for block in out:
            if start <= block[1]:          # touches or overlaps this block
                block[0] = min(block[0], start)
                block[1] = max(block[1], end)
                placed = True
                break
        if not placed:
            out.append([start, end])
    return [(b[0], b[1]) for b in sorted(out)]