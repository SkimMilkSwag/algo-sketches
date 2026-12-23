"""Weighted interval scheduling — DP, memoised recursion, and brute force.

The repo already has ``interval_scheduling.py`` (unweighted: MAXIMUM number of
non-overlapping intervals). This module adds the WEIGHTED version: each
interval carries a value, and you want the maximum-total-value selection of
non-overlapping intervals. Three implementations, because the three shapes
teach different things:

  - ``weighted_schedule_dp(intervals)``: sort by end time, then DP over "best
    total using intervals ending at or before index i". For each interval, the
    choice is skip it, or take it plus the best compatible prefix (found by
    bisect on end times). O(n log n). THE production answer.

  - ``weighted_schedule_memo(intervals)``: top-down memoised recursion over
    the same recurrence — identical answers, different mental model. Useful
    when the recurrence has side conditions that don't fit a clean array DP.

  - ``weighted_schedule_brute(intervals)``: exponential subset enumeration for
    tiny inputs — the honest cross-check that catches off-by-one in the
    "compatible prefix" bisect (the classic bug: including an interval that
    TOUCHES rather than strictly precedes).

Overlap convention (pinned): intervals [s1,e1] and [s2,e2] are compatible when
e1 <= s2 — touching endpoints are allowed (half-open thinking). Tests pin both
conventions explicitly so a future refactor can't silently flip it.

Public surface: weighted_schedule_dp, weighted_schedule_memo,
weighted_schedule_brute, selected_intervals_dp (the actual chosen intervals),
ScheduleError. Intervals are (start, end, value) triples.

Time O(n log n) dp/memo; O(2^n) brute. Space O(n).
"""

from __future__ import annotations

import bisect

__all__ = [
    "weighted_schedule_dp",
    "weighted_schedule_memo",
    "weighted_schedule_brute",
    "selected_intervals_dp",
    "ScheduleError",
]


class ScheduleError(ValueError):
    """Bad input: negative-length interval, empty list where non-empty expected."""


def _validate(intervals: list[tuple[float, float, float]]) -> None:
    for s, e, v in intervals:
        if e < s:
            raise ScheduleError(f"interval ({s}, {e}) has end before start")


def weighted_schedule_dp(intervals: list[tuple[float, float, float]]) -> float:
    """Max total value of non-overlapping intervals. Sort + DP + bisect. O(n log n).

    Compatibility: e1 <= s2 (touching endpoints OK). The DP processes intervals
    in end-time order; for interval i, ``p(i)`` = the last index whose end <=
    interval i's start (found by bisect), and the recurrence is
    best[i] = max(best[i-1], value_i + best[p(i)]).
    """
    _validate(intervals)
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda t: t[1])          # by end time
    ends = [iv[1] for iv in ordered]
    n = len(ordered)
    best = [0.0] * (n + 1)                                   # best[k] = answer for first k intervals
    for i in range(1, n + 1):
        s, e, v = ordered[i - 1]
        # p = number of intervals whose end <= s (compatible prefix length).
        p = bisect.bisect_right(ends, s, 0, i - 1)
        take = v + best[p]
        skip = best[i - 1]
        best[i] = max(take, skip)
    return best[n]


def weighted_schedule_memo(intervals: list[tuple[float, float, float]]) -> float:
    """Top-down memoised recursion over the same recurrence. O(n log n).

    Identical answers to weighted_schedule_dp — the value of having both is
    that the memoised form generalises when the DP array doesn't fit (side
    conditions, multi-dimensional state).
    """
    _validate(intervals)
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda t: t[1])
    ends = [iv[1] for iv in ordered]
    memo: dict[int, float] = {}

    def solve(i: int) -> float:
        """Best total using the first i intervals (i counts from 1)."""
        if i == 0:
            return 0.0
        if i in memo:
            return memo[i]
        s, e, v = ordered[i - 1]
        p = bisect.bisect_right(ends, s, 0, i - 1)
        result = max(v + solve(p), solve(i - 1))
        memo[i] = result
        return result

    return solve(len(ordered))


def weighted_schedule_brute(intervals: list[tuple[float, float, float]]) -> float:
    """Reference: enumerate all subsets, keep compatible ones. O(2^n * n)."""
    _validate(intervals)
    if not intervals:
        return 0.0
    n = len(intervals)
    best = 0.0
    for mask in range(1 << n):
        chosen = [intervals[i] for i in range(n) if mask & (1 << i)]
        chosen.sort(key=lambda t: t[1])
        ok = True
        total = 0.0
        prev_end = None
        for s, e, v in chosen:
            if prev_end is not None and s < prev_end:
                ok = False
                break
            total += v
            prev_end = e
        if ok:
            best = max(best, total)
    return best


def selected_intervals_dp(intervals: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """The actual chosen intervals (not just the total). Same DP, with backtracking.

    Walks the best[] array backwards: at each step, if best[i] came from taking
    interval i, include it and jump to best[p(i)]; otherwise skip. Reverses at
    the end so the result is start-time ordered.
    """
    _validate(intervals)
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda t: t[1])
    ends = [iv[1] for iv in ordered]
    n = len(ordered)
    best = [0.0] * (n + 1)
    for i in range(1, n + 1):
        s, e, v = ordered[i - 1]
        p = bisect.bisect_right(ends, s, 0, i - 1)
        best[i] = max(v + best[p], best[i - 1])
    # Backtrack.
    chosen: list[tuple[float, float, float]] = []
    i = n
    while i > 0:
        s, e, v = ordered[i - 1]
        p = bisect.bisect_right(ends, s, 0, i - 1)
        if best[i] == v + best[p] and v + best[p] >= best[i - 1]:
            chosen.append(ordered[i - 1])
            i = p
        else:
            i -= 1
    chosen.reverse()
    return chosen