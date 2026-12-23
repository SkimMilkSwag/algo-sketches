"""Heap k-way merge — merge k sorted lists with a heap and tuple tie-breaks.

Merging k sorted sequences into one sorted sequence is the classic heap use:
push each list's first element (tagged with its list index), pop the smallest,
append it to the output, and push that list's next element. The heap holds at
most k items, so the whole merge is O(N log k) for N total elements — versus
O(N log N) for "concatenate and sort" or O(N*k) for repeated linear scans.

The tie-break detail is what makes this more than ``heapq.heappush((value, x))``:
when two lists hold equal values, comparing the VALUES alone leaves the heap
free to pick either — fine for output order, but it makes the merge unstable
across runs if values ever become non-comparable or if callers need
list-priority ties. Tagging each heap entry as ``(value, list_index, element)``
makes every comparison total: equal values fall back to list index (earlier
list wins), so the merge is deterministic and stable.

Public surface:

  - kway_merge(lists): merged sorted list, stable across equal values
  - kway_merge_with_source(lists): merged (value, source_index) pairs — for
    callers that need to know which list each element came from
  - kway_merge_brute(lists): concatenate-and-sort reference for tests

Time O(N log k), space O(k) heap + O(N) output.
"""

from __future__ import annotations

import heapq

__all__ = ["kway_merge", "kway_merge_with_source", "kway_merge_brute"]


def kway_merge(lists: list[list]) -> list:
    """Merge k sorted lists into one sorted list. O(N log k).

    Heap entries are ``(value, list_index, position)`` — the list index is the
    tie-break, so equal values come out in list order (stable merge). Elements
    must be mutually comparable; mixed types raise from heapq's comparisons.
    Empty lists in the input are skipped; an empty input gives [].
    """
    heap: list[tuple] = []
    for li, lst in enumerate(lists):
        if lst:
            heap.append((lst[0], li, 0))
    heapq.heapify(heap)
    out = []
    while heap:
        value, li, pos = heapq.heappop(heap)
        out.append(value)
        nxt = pos + 1
        if nxt < len(lists[li]):
            heapq.heappush(heap, (lists[li][nxt], li, nxt))
    return out


def kway_merge_with_source(lists: list[list]) -> list[tuple]:
    """Merged ``(value, source_index)`` pairs — same order as :func:`kway_merge`.

    Useful when the caller needs provenance (which input list an element came
    from) without re-deriving it. Tie-break is identical: earlier list first.
    """
    heap: list[tuple] = []
    for li, lst in enumerate(lists):
        if lst:
            heap.append((lst[0], li, 0))
    heapq.heapify(heap)
    out = []
    while heap:
        value, li, pos = heapq.heappop(heap)
        out.append((value, li))
        nxt = pos + 1
        if nxt < len(lists[li]):
            heapq.heappush(heap, (lists[li][nxt], li, nxt))
    return out


def kway_merge_brute(lists: list[list]) -> list:
    """Reference: concatenate everything and sort. O(N log N), but honest."""
    merged = []
    for lst in lists:
        merged.extend(lst)
    return sorted(merged)