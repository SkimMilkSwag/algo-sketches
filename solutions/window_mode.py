"""Sliding window mode — most-frequent-in-window via lazy heap, brute reference.

The repo already has ``sliding_max.py`` (window MAXIMUM via deque). This module
adds the window MODE problem: for each window position, the most frequent value
inside it. The classic solution is a lazy heap over a frequency map:

  - Keep ``freq[value]`` counts as the window slides (increment on entry,
    decrement on exit).
  - Push (−count, value) onto a max-heap whenever a count increases.
  - On query, pop stale entries (top count != current freq of that value) until
    the top is fresh; its value is the mode. Ties broken by SMALLEST value
    (pinned explicitly — heap ordering makes this free).

Lazy deletion means the heap can hold outdated entries; the staleness check is
what keeps answers correct. The brute reference recomputes frequencies from
scratch per window — O(n * k) but honest.

Public surface:

  - window_mode(nums, k): list of (mode_value, mode_count) per window position
  - window_mode_brute(nums, k): reference
  - WindowSizeError for k <= 0 or k > len(nums)

Time O(n log n) worst case (each element pushed once, popped at most once).
Space O(n).
"""

from __future__ import annotations

import heapq
from collections import Counter

__all__ = ["window_mode", "window_mode_brute", "WindowSizeError"]


class WindowSizeError(ValueError):
    """Bad window size: k <= 0 or k > len(nums)."""


def window_mode(nums: list[int], k: int) -> list[tuple[int, int]]:
    """(mode value, mode count) for every length-k window. Lazy-heap solution.

    Ties (two values with equal counts) resolve to the SMALLER value — the heap
    key (-count, value) makes that ordering fall out naturally.
    """
    if k <= 0:
        raise WindowSizeError(f"k must be positive, got {k}")
    if k > len(nums):
        raise WindowSizeError(f"k={k} exceeds len(nums)={len(nums)}")
    freq: dict[int, int] = {}
    heap: list[tuple[int, int]] = []
    out: list[tuple[int, int]] = []

    def bump(v: int) -> None:
        freq[v] = freq.get(v, 0) + 1
        heapq.heappush(heap, (-freq[v], v))

    for i, x in enumerate(nums):
        bump(x)
        if i >= k:
            # Remove the exiting element BEFORE querying this window.
            exit_v = nums[i - k]
            freq[exit_v] -= 1
            # (Stale heap entries for exit_v are cleaned on next query.)
        if i >= k - 1:
            # Pop stale tops: count no longer matches the value's current freq.
            while True:
                neg_c, v = heap[0]
                if freq.get(v, 0) == -neg_c:
                    break
                heapq.heappop(heap)
            neg_c, v = heap[0]
            out.append((v, -neg_c))
    return out


def window_mode_brute(nums: list[int], k: int) -> list[tuple[int, int]]:
    """Reference: Counter over each window. O(n * k)."""
    if k <= 0:
        raise WindowSizeError(f"k must be positive, got {k}")
    if k > len(nums):
        raise WindowSizeError(f"k={k} exceeds len(nums)={len(nums)}")
    out = []
    for i in range(len(nums) - k + 1):
        c = Counter(nums[i : i + k])
        # Max count, ties -> smallest value: sort by (-count, value).
        best = min(c.items(), key=lambda kv: (-kv[1], kv[0]))
        out.append(best)
    return out