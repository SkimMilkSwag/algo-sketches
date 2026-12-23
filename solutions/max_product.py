"""Kadane variant — maximum-product subarray with sign-flip DP.

The repo already has ``maximum_subarray.py`` (Kadane for max SUM). This module
adds the sibling problem that trips people up: MAXIMUM PRODUCT. The trick is
running TWO Kadane passes at once — a "max so far ending here" and a "min so
far ending here" — because a negative number turns the running min into the
running max when multiplied. One pass, O(n), no sign bookkeeping bugs.

Why both directions: with sums you only need max-ending-here. With products,
the most negative prefix product can become the biggest positive one after a
negative element, so the min track is load-bearing. Dropping it (the classic
mistake) fails on inputs like [-2, 3, -4] where the answer is 24 but a
max-only DP reports 3.

Public surface:

  - max_product(nums): maximum product of a contiguous non-empty subarray,
    O(n), returns None for empty input
  - max_product_indices(nums): (lo, hi) index pair achieving the product
  - max_product_brute(nums): O(n^2) all-subarray reference

Time O(n). Space O(1).
"""

from __future__ import annotations

__all__ = ["max_product", "max_product_indices", "max_product_brute"]


def max_product(nums: list[float]) -> float | None:
    """Maximum product of a contiguous subarray. O(n), two-track Kadane.

    Returns None for empty input (no non-empty subarray exists).
    """
    if not nums:
        return None
    best = cur_max = cur_min = nums[0]
    for x in nums[1:]:
        # Candidates for "best product ending at x": extend the previous max,
        # extend the previous min (sign flip), or start fresh at x.
        cands = (cur_max * x, cur_min * x, x)
        new_max = max(cands)
        new_min = min(cur_max * x, cur_min * x, x)
        cur_max, cur_min = new_max, new_min
        best = max(best, cur_max)
    return best


def max_product_indices(nums: list[float]) -> tuple[int, int] | None:
    """(lo, hi) index pair of the maximum-product subarray. O(n) with tracking."""
    if not nums:
        return None
    best = cur_max = cur_min = nums[0]
    best_lo = best_hi = 0
    # Track segment starts for each track.
    cur_max_start = cur_min_start = 0
    for i in range(1, len(nums)):
        x = nums[i]
        # Max track: choose among extending max-min, or restarting at i.
        if cur_max * x >= cur_min * x and cur_max * x >= x:
            new_max, new_start = cur_max * x, cur_max_start
        elif cur_min * x >= x:
            new_max, new_start = cur_min * x, cur_min_start
        else:
            new_max, new_start = x, i
        # Min track (independent choice).
        if cur_min * x <= cur_max * x and cur_min * x <= x:
            new_min, new_min_start = cur_min * x, cur_min_start
        elif cur_max * x <= x:
            new_min, new_min_start = cur_max * x, cur_max_start
        else:
            new_min, new_min_start = x, i
        cur_max, cur_max_start = new_max, new_start
        cur_min, cur_min_start = new_min, new_min_start
        if cur_max > best:
            best = cur_max
            best_lo, best_hi = cur_max_start, i
    return (best_lo, best_hi)


def max_product_brute(nums: list[float]) -> float | None:
    """Reference: every subarray product. O(n^2)."""
    if not nums:
        return None
    best = nums[0]
    for i in range(len(nums)):
        prod = 1.0
        for j in range(i, len(nums)):
            prod *= nums[j]
            if prod > best:
                best = prod
    return best