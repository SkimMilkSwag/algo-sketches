"""Minimum window substring — smallest substring of ``s`` containing all of ``t``.

LeetCode 76. The two-pointer sliding window is the whole trick: expand the
right edge one character at a time, and whenever the window holds *every*
character of ``t`` (with the right multiplicities), shrink the left edge as
far as it can go while still covering ``t``. Each character is pushed and
popped at most once, so the sweep is O(n) with an O(alphabet) frequency map —
no nested loops over every (start, end) pair needed in the fast path.

Counting details that make or break this problem:

  - ``need`` counts characters of ``t``; ``have`` counts what the window holds.
  - A window is *covering* when every character has ``have[c] >= need[c]``.
    Tracking a single "formed" counter (characters whose count is satisfied)
    avoids re-scanning the whole map each step.
  - Duplicates in ``t`` matter: "aab" needs two a's, and a window with one a
    is not covering even though it contains both distinct characters.

Public surface:

  - min_window(s, t): the minimum covering substring, or "" when none exists
  - min_window_indices(s, t): (start, end) inclusive indices of that window,
    (-1, -1) when unreachable — same sweep, extra bookkeeping
  - min_window_brute(s, t): O(n * m) reference over every start position

Time O(n + m), space O(alphabet). Empty ``t`` raises ValueError (every window
trivially covers it — the answer would be degenerate).
"""

from collections import Counter

__all__ = ["min_window", "min_window_indices", "min_window_brute"]


def min_window(s: str, t: str) -> str:
    """Smallest substring of ``s`` that contains all characters of ``t``.

    Sliding window with a formed-counter fast path: ``missing`` counts how
    many distinct characters of ``t`` are still unsatisfied by the current
    window; when it hits zero the window covers ``t`` and the left edge is
    pulled in as far as possible while coverage holds. The shortest such
    window encountered is the answer.
    """
    if not t:
        raise ValueError("minimum window of an empty t")
    need = Counter(t)
    have: Counter[str] = Counter()
    missing = len(need)
    best_start = best_len = -1
    left = 0
    for right, ch in enumerate(s):
        have[ch] += 1
        if ch in need and have[ch] == need[ch]:
            missing -= 1
        while missing == 0:
            # Covering window: record it, then try to shrink from the left.
            length = right - left + 1
            if best_len == -1 or length < best_len:
                best_start, best_len = left, length
            left_ch = s[left]
            have[left_ch] -= 1
            if left_ch in need and have[left_ch] < need[left_ch]:
                missing += 1
            left += 1
    if best_len == -1:
        return ""
    return s[best_start : best_start + best_len]


def min_window_indices(s: str, t: str) -> tuple[int, int]:
    """``(start, end)`` inclusive indices of the minimum window; ``(-1, -1)``.

    Identical sweep to :func:`min_window`, keeping the winning left edge and
    length instead of slicing. Ties (two windows of equal minimum length) go
    to the earliest one, matching the strict ``<`` comparison in the sweep.
    """
    if not t:
        raise ValueError("minimum window of an empty t")
    need = Counter(t)
    have: Counter[str] = Counter()
    missing = len(need)
    best_start = best_len = -1
    left = 0
    for right, ch in enumerate(s):
        have[ch] += 1
        if ch in need and have[ch] == need[ch]:
            missing -= 1
        while missing == 0:
            length = right - left + 1
            if best_len == -1 or length < best_len:
                best_start, best_len = left, length
            left_ch = s[left]
            have[left_ch] -= 1
            if left_ch in need and have[left_ch] < need[left_ch]:
                missing += 1
            left += 1
    if best_len == -1:
        return (-1, -1)
    return (best_start, best_start + best_len - 1)


def min_window_brute(s: str, t: str) -> str:
    """O(n * m) reference: every start position, extend until covered.

    Same contract as :func:`min_window` (ValueError on empty ``t``). For each
    start index it scans forward counting characters until the window covers
    ``t``, then keeps the shortest covering window found. Slow on purpose —
    the sliding-window version has something honest to be caught against.
    """
    if not t:
        raise ValueError("minimum window of an empty t")
    need = Counter(t)
    best = ""
    for start in range(len(s)):
        have: Counter[str] = Counter()
        missing = len(need)
        for end in range(start, len(s)):
            ch = s[end]
            have[ch] += 1
            if ch in need and have[ch] == need[ch]:
                missing -= 1
            if missing == 0:
                window = s[start : end + 1]
                if not best or len(window) < len(best):
                    best = window
                break
    return best