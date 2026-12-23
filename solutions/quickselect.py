"""Quickselect — O(n) average kth-smallest selection with randomised pivot.

The selection cousin of quicksort: partition around a pivot, then recurse into
ONLY the side containing the kth element. Average O(n) (the recursion shrinks
geometrically in expectation), worst O(n^2) on adversarial inputs — which the
randomised pivot makes vanishingly rare. No full sort, no heap, just one
Hoare-style partition pass per level.

The randomised pivot is the whole defence against sorted/reverse-sorted input:
pick the pivot uniformly at random each level, and no input can force the
worst case consistently. Tests pin both the average behaviour (random inputs
match ``sorted()[k]``) and the deterministic edge cases (duplicates, k=0,
k=n-1, single element).

Public surface:

  - quickselect(nums, k): the kth smallest (0-based); raises on bad k or empty
  - quickselect_in_place(nums, k): same, mutating the input list
  - nth_smallest_sorted(nums, k): sorted-reference for tests

Time O(n) average, O(n^2) worst; space O(1) in-place / O(n) copy variant.
"""

from __future__ import annotations

import random

__all__ = ["quickselect", "quickselect_in_place", "nth_smallest_sorted"]


def quickselect(nums: list[int], k: int) -> int:
    """The kth smallest element of ``nums`` (0-based), average O(n).

    Copy-then-select variant: the input is not mutated. Raises ValueError on
    empty input or out-of-range k. Randomised pivot via the module-level
    ``random`` — seed it (``random.seed(x)``) for reproducible runs.
    """
    if not nums:
        raise ValueError("quickselect of an empty list")
    if not 0 <= k < len(nums):
        raise ValueError(f"k={k} out of range 0..{len(nums) - 1}")
    work = list(nums)
    return _select(work, 0, len(work) - 1, k)


def quickselect_in_place(nums: list[int], k: int) -> int:
    """Same as :func:`quickselect` but mutates ``nums`` (partitions it).

    After the call, ``nums[k]`` holds the answer and elements around it are
    partially ordered — a side effect callers can exploit or ignore.
    """
    if not nums:
        raise ValueError("quickselect of an empty list")
    if not 0 <= k < len(nums):
        raise ValueError(f"k={k} out of range 0..{len(nums) - 1}")
    return _select(nums, 0, len(nums) - 1, k)


def _select(arr: list[int], lo: int, hi: int, k: int) -> int:
    """Lomuto-partition selection loop; randomised pivot each level."""
    while lo < hi:
        pivot_idx = random.randint(lo, hi)
        arr[pivot_idx], arr[hi] = arr[hi], arr[pivot_idx]  # pivot to the end
        store = lo
        for j in range(lo, hi):
            if arr[j] <= arr[hi]:
                arr[store], arr[j] = arr[j], arr[store]
                store += 1
        arr[store], arr[hi] = arr[hi], arr[store]  # pivot into place
        if k == store:
            return arr[store]
        if k < store:
            hi = store - 1
        else:
            lo = store + 1
    return arr[lo]


def nth_smallest_sorted(nums: list[int], k: int) -> int:
    """Reference: sort and index. O(n log n), but honest."""
    if not nums:
        raise ValueError("quickselect of an empty list")
    if not 0 <= k < len(nums):
        raise ValueError(f"k={k} out of range 0..{len(nums) - 1}")
    return sorted(nums)[k]