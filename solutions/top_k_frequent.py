"""Top-k frequent elements — heap-of-size-k vs Counter.most_common.

Given a list of integers (and k), return the k most frequent elements. Two
clean implementations, cross-checked against each other:

  - ``top_k_frequent(nums, k)``: count frequencies with a dict, then keep a
    MIN-heap of size k keyed by (-count, value)... actually keyed by count:
    push (count, value); when the heap exceeds k, pop the smallest count.
    O(n log k) — the heap never holds more than k+1 items. Ties (equal counts)
    break by VALUE ascending via the tuple compare, which is deterministic and
    pinned in tests.

  - ``top_k_most_common(nums, k)``: Counter.most_common(k) — the stdlib one-
    liner. Its tie order is insertion-order-dependent (first-seen wins), which
    differs from the heap's value-ascending tie-break; tests account for that
    by comparing as multisets when counts tie.

Why both? The heap version is the interview answer (and the one that scales
when k << n and you can't afford a full sort); the Counter version is what
you actually write at work. Having both in one module makes the trade-off
visible: O(n log k) vs O(n + k log k)-ish, deterministic ties vs insertion
ties.

Public surface:

  - top_k_frequent(nums, k): list of values, heap-based, ties by value asc
  - top_k_most_common(nums, k): Counter.most_common wrapper
  - frequency_table(nums): dict value -> count (the shared first step)

Time O(n log k) / O(n + k log k), space O(distinct).
"""

from __future__ import annotations

import heapq
from collections import Counter

__all__ = ["top_k_frequent", "top_k_most_common", "frequency_table"]


def frequency_table(nums: list[int]) -> dict[int, int]:
    """value -> count for every distinct value. O(n)."""
    return dict(Counter(nums))


def top_k_frequent(nums: list[int], k: int) -> list[int]:
    """The k most frequent values; ties break by value ascending. O(n log k).

    Min-heap of (count, value) capped at size k: each new entry is pushed, and
    when the heap exceeds k the smallest (count, value) is popped — leaving the
    k largest. Tuple comparison makes equal counts fall back to value order,
    so the result is deterministic regardless of input order. k <= 0 gives [];
    k >= len(distinct) gives all of them (sorted by the same rule).
    """
    if k <= 0:
        return []
    freq = frequency_table(nums)
    heap: list[tuple[int, int]] = []
    for value, count in freq.items():
        heapq.heappush(heap, (count, value))
        if len(heap) > k:
            heapq.heappop(heap)
    # Heap holds the top k but in heap order; sort by (-count, value) for a
    # canonical output: most frequent first, ties by value ascending.
    heap.sort(key=lambda cv: (-cv[0], cv[1]))
    return [value for _, value in heap]


def top_k_most_common(nums: list[int], k: int) -> list[int]:
    """Counter.most_common(k) wrapper — the stdlib one-liner. O(n + k log k).

    Tie order follows first-encountered insertion order (Counter's documented
    behaviour), which differs from :func:`top_k_frequent`'s value-ascending
    tie-break; compare as multisets when counts tie, or pin the difference in
    tests.
    """
    if k <= 0:
        return []
    return [value for value, _ in Counter(nums).most_common(k)]