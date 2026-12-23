"""Two-sum variants — sorted two-pointer and hash-map, cross-checked.

The repo already has ``two_sum.py`` (hash map, O(n), returns indices). This
module adds the SECOND classic approach and pins the relationship between them:

  - ``two_sum_sorted(nums, target)``: sort a copy, then two-pointer sweep from
    both ends — O(n log n) for the sort, O(n) for the sweep, O(1) extra space
    beyond the sorted copy. Returns the pair of VALUES (not indices), because
    after sorting the original indices are gone unless you carry them.
  - ``two_sum_indices(nums, target)``: the hash-map version returning original
    indices — same contract as solutions/two_sum.py, re-exposed here so the
    cross-check test lives next to both implementations.
  - ``count_pairs(nums, target)``: how many INDEX PAIRS (i < j) sum to target —
    the counting variant that trips people up (duplicates multiply pairs).

Why keep both? The two-pointer version is the one that generalises (3-sum,
container-with-most-water, pair-sum-in-sorted-array); the hash-map version is
the one that works on unsorted input in one pass. Having both side by side,
cross-checked on random arrays, makes the trade-off concrete: sorted-input
advantage vs single-pass convenience.

Time O(n log n) / O(n), space O(n) for the sorted copy / O(n) hash map.
"""

from __future__ import annotations

__all__ = ["two_sum_sorted", "two_sum_indices", "count_pairs"]


def two_sum_sorted(nums: list[int], target: int) -> tuple[int, int] | None:
    """Two-pointer sweep over a sorted copy; returns (smaller, larger) VALUES.

    O(n log n) for the sort + O(n) sweep. Returns None when no pair sums to
    the target. The pair is returned value-sorted (smaller first) — indices
    are not preserved, which is the honest cost of sorting.
    """
    ordered = sorted(nums)
    lo, hi = 0, len(ordered) - 1
    while lo < hi:
        s = ordered[lo] + ordered[hi]
        if s == target:
            return (ordered[lo], ordered[hi])
        if s < target:
            lo += 1
        else:
            hi -= 1
    return None


def two_sum_indices(nums: list[int], target: int) -> tuple[int, int] | None:
    """Hash-map version: original indices of a pair summing to target.

    One pass, O(n) time and space. Returns the FIRST such pair found scanning
    left to right (the hash map records the earliest index for each value), or
    None when no pair exists. Same semantics as solutions/two_sum.py's
    ``two_sum`` — re-exposed here so the cross-check test has both in scope.
    """
    seen: dict[int, int] = {}
    for i, x in enumerate(nums):
        need = target - x
        if need in seen:
            return (seen[need], i)
        seen.setdefault(x, i)  # earliest index wins for duplicate values
    return None


def count_pairs(nums: list[int], target: int) -> int:
    """Number of index pairs (i < j) with nums[i] + nums[j] == target.

    Duplicates multiply: [1, 1, 1] with target 2 has THREE pairs. Counted via
    a running hash map — for each j, add the number of earlier elements equal
    to target - nums[j]. O(n).
    """
    seen: dict[int, int] = {}
    total = 0
    for x in nums:
        total += seen.get(target - x, 0)
        seen[x] = seen.get(x, 0) + 1
    return total