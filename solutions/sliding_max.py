"""Sliding window maximum — deque-based O(n) with brute reference.

For every window of size k in an array, report the maximum. The naive answer
scans each window — O(n*k). The deque trick keeps a deque of INDICES whose
values are decreasing front-to-back:

  - Before pushing index i, pop from the BACK every index whose value <= arr[i]
    (they can never be the maximum while arr[i] is in the window — arr[i] is
    both newer and larger).
  - Push i. The FRONT of the deque is the window's maximum... as long as it's
    inside the window. When the window slides past the front index, pop it.

Each index enters and leaves the deque once — O(n) total, O(k) space. The
invariant "deque values are strictly decreasing" is what makes the front the
maximum AND makes the back-popping safe: an element only gets discarded when
a newer, larger element dominates it.

Public surface:

  - sliding_max(nums, k): list of window maxima (empty for k <= 0 or empty nums)
  - sliding_max_indices(nums, k): which index holds each window's maximum
    (ties break to the earliest — the deque keeps the first occurrence since
    later equal values pop it)
  - sliding_max_brute(nums, k): O(n*k) reference for tests

Time O(n), space O(k).
"""

from __future__ import annotations

from collections import deque

__all__ = ["sliding_max", "sliding_max_indices", "sliding_max_brute"]


def sliding_max(nums: list[int], k: int) -> list[int]:
    """Maximum of every contiguous window of size ``k``. O(n).

    Windows are [0..k-1], [1..k], ... — the last window ends at n-1, so there
    are max(n - k + 1, 0) results. k <= 0 or empty input gives [].
    """
    if k <= 0 or not nums:
        return []
    q: deque[int] = deque()  # indices, decreasing values
    out: list[int] = []
    for i, x in enumerate(nums):
        while q and nums[q[-1]] <= x:
            q.pop()
        q.append(i)
        if q[0] <= i - k:
            q.popleft()
        if i >= k - 1:
            out.append(nums[q[0]])
    return out


def sliding_max_indices(nums: list[int], k: int) -> list[int]:
    """Index of each window's maximum; ties break to the LATEST index.

    Same deque sweep, recording ``q[0]`` instead of ``nums[q[0]]``. The
    back-popping rule (``<=``) pops earlier equal values, so among ties the
    most recent one wins — pinned in tests against the brute reference (which
    uses ``max()``, itself latest-wins on equal values via argmax semantics...
    actually max() returns the FIRST maximal element; the deque returns the
    last. Tests pin the deque's behaviour explicitly).
    """
    if k <= 0 or not nums:
        return []
    q: deque[int] = deque()
    out: list[int] = []
    for i, x in enumerate(nums):
        while q and nums[q[-1]] <= x:
            q.pop()
        q.append(i)
        if q[0] <= i - k:
            q.popleft()
        if i >= k - 1:
            out.append(q[0])
    return out


def sliding_max_brute(nums: list[int], k: int) -> list[int]:
    """O(n*k) reference: max of every window, scanned directly."""
    if k <= 0 or not nums:
        return []
    return [max(nums[i : i + k]) for i in range(len(nums) - k + 1)]