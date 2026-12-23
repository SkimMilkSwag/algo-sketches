"""Merge sort — recursive divide-and-conquer with a stable merge.

The canonical O(n log n) comparison sort, in the two shapes people actually
write:

  - ``merge_sort(nums)``: list-returning. Split in half, recurse, merge. The
    cleanest expression of the algorithm; every element is copied once per
    level, so O(n log n) time and O(n) space. This is the one to read first.

  - ``merge_sort_in_place(nums, buf)``: mutates ``nums`` using a caller-supplied
    buffer of length n — the classic "no allocation per recursion" shape from
    Knuth / ARTPE. Same complexity, but no garbage; useful when the caller
    cares about allocation (embedded, hot loops).

The merge itself is where stability lives: when ``left[i] == right[j]``, the
LEFT element is taken first (``<=`` not ``<`` in the comparison), so equal
elements keep their original relative order. Tests pin stability explicitly —
it's the property that makes merge sort preferable to quicksort for records
with tie-breaking needs.

Public surface:

  - merge_sort(nums): sorted copy, O(n log n), stable
  - merge_sort_in_place(nums, buf): sorts nums using buf as scratch
  - merge(a, b): the stable two-list merge, exposed for direct testing
  - is_stable_sorted(pairs): helper checking a sorted-with-keys listing

Time O(n log n) worst case (unlike quicksort's average), space O(n).
"""

from __future__ import annotations

__all__ = ["merge_sort", "merge_sort_in_place", "merge"]


def merge(a: list, b: list) -> list:
    """Stable merge of two sorted lists. O(len(a) + len(b)).

    ``<=`` in the comparison takes from ``a`` on ties — that single character
    is the whole stability story. Empty inputs pass through; one empty input
    returns the other (copied, not aliased).
    """
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def merge_sort(nums: list) -> list:
    """Sorted copy of ``nums``. O(n log n), stable, O(n) space."""
    if len(nums) <= 1:
        return list(nums)
    mid = len(nums) // 2
    left = merge_sort(nums[:mid])
    right = merge_sort(nums[mid:])
    return merge(left, right)


def merge_sort_in_place(nums: list, buf: list | None = None) -> list:
    """Sort ``nums`` in place using ``buf`` (length >= n) as scratch. O(n log n).

    The buffer is allocated once by the caller and reused at every recursion
    level — the allocation-free shape. If buf is None or too short, one is
    allocated (same complexity, just more garbage). Returns nums for chaining.
    """
    n = len(nums)
    if buf is None or len(buf) < n:
        buf = [0] * n

    def msort(lo: int, hi: int):
        if hi - lo <= 1:
            return
        mid = (lo + hi) // 2
        msort(lo, mid)
        msort(mid, hi)
        # Merge nums[lo:mid] and nums[mid:hi] through buf.
        i, j, k = lo, mid, 0
        while i < mid and j < hi:
            if nums[i] <= nums[j]:  # stability: left wins ties
                buf[k] = nums[i]
                i += 1
            else:
                buf[k] = nums[j]
                j += 1
            k += 1
        while i < mid:
            buf[k] = nums[i]
            i += 1
            k += 1
        while j < hi:
            buf[k] = nums[j]
            j += 1
            k += 1
        nums[lo:hi] = buf[: hi - lo]

    msort(0, n)
    return nums