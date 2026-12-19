"""Maximum subarray — best contiguous run's sum, with index reconstruction.

Kadane's algorithm: sweep left to right keeping the best sum ending at each
position. At index i the choice is "extend the previous best-ending run" or
"start fresh here"; taking max(prev, 0) before adding a[i] is exactly that
choice folded into one line. The global maximum over all positions is the
answer — no nested loop needed.

Index reconstruction rides along for free: while sweeping, remember the start
index of the run currently being extended (reset to i whenever the fresh-start
branch wins). When a new global best is found, snapshot that start index too,
so the winning (start, end) pair comes out of the same single pass.

  - maximum_subarray(nums): sum of the best contiguous subarray
  - maximum_subarray_indices(nums): (best_sum, start, end) inclusive indices
  - maximum_subarray_brute(nums): O(n^2) reference over every (start, end)

Time O(n), space O(1). Empty input raises ValueError (no subarray exists);
all-negative input is handled — the best run is the single largest element.
"""

__all__ = [
    "maximum_subarray",
    "maximum_subarray_indices",
    "maximum_subarray_brute",
]


def maximum_subarray(nums: list[int]) -> int:
    """Sum of the maximum-sum contiguous subarray of ``nums``.

    Kadane's sweep: ``best_ending_here`` is the best sum of a run ending at
    the current index, clamped at zero before each addition so a losing prefix
    never drags the next element down. The answer is the largest value it ever
    takes. An all-negative array still works — the clamp only discards runs
    that are worse than starting fresh, and a single negative element beats
    an empty run only when every element is negative (the max over positions).
    """
    if not nums:
        raise ValueError("maximum subarray of an empty list")
    best_ending_here = nums[0]
    best_overall = nums[0]
    for x in nums[1:]:
        best_ending_here = max(x, best_ending_here + x)
        if best_ending_here > best_overall:
            best_overall = best_ending_here
    return best_overall


def maximum_subarray_indices(nums: list[int]) -> tuple[int, int, int]:
    """Return ``(best_sum, start, end)`` with inclusive indices.

    Same Kadane sweep as :func:`maximum_subarray`, plus the bookkeeping that
    recovers *where* the winning run is: ``run_start`` marks the beginning of
    the run currently being extended (reset to ``i`` whenever starting fresh
    beats extending), and every new global best snapshots it. Ties break
    toward the earliest run, matching what a left-to-right sweep finds first.
    """
    if not nums:
        raise ValueError("maximum subarray of an empty list")
    best_ending_here = nums[0]
    best_overall = nums[0]
    best_start = 0
    best_end = 0
    run_start = 0
    for i, x in enumerate(nums[1:], start=1):
        if best_ending_here + x < x:
            # Starting fresh beats extending: the new run begins at i.
            best_ending_here = x
            run_start = i
        else:
            best_ending_here += x
        if best_ending_here > best_overall:
            best_overall = best_ending_here
            best_start = run_start
            best_end = i
    return (best_overall, best_start, best_end)


def maximum_subarray_brute(nums: list[int]) -> int:
    """O(n^2) reference: try every (start, end) pair, keep the best sum.

    Same contract as :func:`maximum_subarray` (ValueError on empty input).
    Tests cross-check the two on random arrays; the quadratic version exists
    only so a Kadane bug has something honest to be caught against.
    """
    if not nums:
        raise ValueError("maximum subarray of an empty list")
    best = nums[0]
    for i in range(len(nums)):
        total = 0
        for j in range(i, len(nums)):
            total += nums[j]
            if total > best:
                best = total
    return best