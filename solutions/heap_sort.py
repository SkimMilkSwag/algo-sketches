"""Heap sort in place — sift-down heapify and extract loop, stability diagnostics.

The repo already has ``heap.py`` (kth-largest via heapq). This module adds the
IN-PLACE heap sort on a plain list — the algorithm where the heap IS the array:

  - ``sift_down(arr, i, n)``: push element i down until it sits below both
    children. The O(log n) core of everything heap-based. Iterative (no
    recursion), with the child comparison written out so the "largest child"
    logic is visible.

  - ``heapify(arr)``: build a max-heap in O(n) — sift down from n//2 - 1 to 0.
    The bottom-up build is what makes heap sort O(n log n) TOTAL instead of
    O(n log n) per element; the leaves need no sifting, which is why the loop
    starts at n//2 - 1.

  - ``heap_sort(arr)``: heapify, then extract-max n times (swap arr[0] with
    arr[n-1], sift down the shrunken heap). IN PLACE — mutates and returns the
    same list. O(n log n) time, O(1) space.

  - ``stability_report(values)``: heap sort is NOT stable (equal elements can
    swap order). The diagnostic builds a list of (value, tag) pairs, heap
    sorts by value alone, and reports how many tagged pairs came out inverted
    — the measurable cost of instability, contrasted with sorted()'s stability.

Why a separate module: heapq hides the sift machinery; heap_sort.py shows it.
The stability report is the teaching payoff — "heap sort is unstable" stops
being a slogan when a test counts the inversions.

Public surface: sift_down, heapify, heap_sort, stability_report, HeapSortError.

Time O(n log n). Space O(1) (in place).
"""

from __future__ import annotations

__all__ = ["sift_down", "heapify", "heap_sort", "stability_report", "HeapSortError"]


class HeapSortError(ValueError):
    """Bad input: negative n, empty-where-nonempty expected."""


def sift_down(arr: list, i: int, n: int) -> None:
    """Sift element at index ``i`` down within arr[:n] until heap-ordered. O(log n).

    Max-heap discipline: while either child is larger than arr[i], swap with
    the LARGER child. Iterative — no recursion depth to worry about. ``n`` is
    the heap boundary (elements at/after n are outside the heap, e.g. the
    sorted tail during extraction).
    """
    while True:
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2
        if left < n and arr[left] > arr[largest]:
            largest = left
        if right < n and arr[right] > arr[largest]:
            largest = right
        if largest == i:
            break                      # heap-ordered: done
        arr[i], arr[largest] = arr[largest], arr[i]
        i = largest


def heapify(arr: list) -> None:
    """Build a max-heap in place, bottom-up. O(n).

    Starts at n//2 - 1 (the last internal node) and sifts down — leaves need
    no work, which is what makes the build linear instead of n*log n.
    """
    n = len(arr)
    for i in range(n // 2 - 1, -1, -1):
        sift_down(arr, i, n)


def heap_sort(arr: list) -> list:
    """In-place heap sort. Mutates AND returns ``arr``. O(n log n), O(1) space.

    Phase 1: heapify (max-heap). Phase 2: extract the max n times — swap
    arr[0] (the max) with the last heap element, sift down the shrunken heap.
    The sorted tail grows from the right; the heap shrinks from the left.
    """
    if not arr:
        return arr
    heapify(arr)
    n = len(arr)
    for end in range(n - 1, 0, -1):
        arr[0], arr[end] = arr[end], arr[0]     # move max to its sorted slot
        sift_down(arr, 0, end)                  # restore the heap on arr[:end]
    return arr


def stability_report(values: list) -> dict:
    """Heap-sort a tagged list and count order inversions among equal values.

    Builds [(value, tag)] pairs, heap sorts by VALUE only (tags ride along),
    then counts pairs of equal-valued elements whose tags came out in the
    "wrong" (descending) order. A stable sort would report 0 inversions;
    sorted() on the same input reports 0 by definition. The contrast is the
    point: heap sort's instability is measurable, not theoretical.
    """
    if not values:
        return {"inversions": 0, "total_pairs": 0, "stable_example": []}
    tagged = [(v, i) for i, v in enumerate(values)]
    # Heap sort by value only: key on [0], tags in [1].
    keyed = [[v, t] for v, t in tagged]
    n = len(keyed)

    def sift(k: int, m: int) -> None:
        while True:
            largest = k
            left = 2 * k + 1
            right = 2 * k + 2
            if left < m and keyed[left][0] > keyed[largest][0]:
                largest = left
            if right < m and keyed[right][0] > keyed[largest][0]:
                largest = right
            if largest == k:
                break
            keyed[k], keyed[largest] = keyed[largest], keyed[k]
            k = largest

    for i in range(n // 2 - 1, -1, -1):
        sift(i, n)
    for end in range(n - 1, 0, -1):
        keyed[0], keyed[end] = keyed[end], keyed[0]
        sift(0, end)
    result = [t for _, t in keyed]
    # Count inversions among equal values: for each value group, count pairs
    # (i < j in output) where tag[i] > tag[j].
    inversions = 0
    groups: dict[object, list[int]] = {}
    for pos, tag in enumerate(result):
        groups.setdefault(tag, []).append(pos)   # placeholder; regroup by value below
    # Regroup properly by VALUE.
    by_value: dict[object, list[int]] = {}
    for pos, (v, t) in enumerate(zip([k[0] for k in keyed], result)):
        by_value.setdefault(v, []).append(t)
    for tags in by_value.values():
        for a in range(len(tags)):
            for b in range(a + 1, len(tags)):
                if tags[a] > tags[b]:
                    inversions += 1
    total_pairs = sum(len(g) * (len(g) - 1) // 2 for g in by_value.values())
    return {"inversions": inversions, "total_pairs": total_pairs, "stable_example": result}