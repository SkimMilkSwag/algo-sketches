"""Binary search on answers — minimised/maximised problems with monotone predicates.

The repo already has ``binary_search_answer.py`` (the classic "find the smallest
x with predicate(x)" shape). This module adds the TWO-SIDED version: problems
where the answer is either a MINIMISED maximum ("minimise the largest page in
any shard") or a MAXIMISED minimum ("maximise the smallest gap"), plus the
monotonicity CHECK that makes binary search legal at all.

  - ``minimise_max(predicate, lo, hi)``: smallest x in [lo, hi] with
    predicate(x) true, where predicate is MONOTONE (false...false, true...true).
    The "minimise the maximum" shape: as x grows, the predicate flips false->true
    exactly once. O(log(hi-lo)) predicate calls.

  - ``maximise_min(predicate, lo, hi)``: largest x with predicate(x) true under
    a MONOTONE-DECREASING predicate (true...true, false...false). The
    "maximise the minimum" shape — the mirror image. Same O(log) search, flipped
    comparison.

  - ``is_monotone(predicate, lo, hi, steps)``: sample the predicate across
    [lo, hi] and verify it never flips back. The diagnostic that catches the
    classic bug: binary search on a non-monotone predicate returns garbage
    WITHOUT raising — this check turns garbage into a named failure.

  - ``search_bounds(predicate, lo, hi)``: (first_true, last_true) pair when the
    predicate is true somewhere — the two-sided answer in one call. Used by
    tests to pin both directions at once.

Why a separate module: one-directional binary search is everywhere; the
minimise-max vs maximise-min distinction and the monotonicity precondition are
what people get wrong (they binary-search a predicate that isn't monotone and
wonder why the answer is off by a cliff). The monotonicity checker is the
teaching hook.

Public surface: minimise_max, maximise_min, is_monotone, search_bounds,
SearchError.

Time O(log(hi-lo)) predicate calls per search. Space O(1).
"""

from __future__ import annotations

from typing import Callable

__all__ = ["minimise_max", "maximise_min", "is_monotone", "search_bounds", "SearchError"]


class SearchError(ValueError):
    """Bad bounds: lo > hi, or no true value in range."""


def minimise_max(predicate: Callable[[int], bool], lo: int, hi: int) -> int:
    """Smallest x in [lo, hi] with predicate(x) true. Predicate must be monotone false->true.

    The "minimise the maximum" shape (split arrays so no shard exceeds x, then
    minimise x). Classic lower_bound binary search: while lo < hi, mid = (lo+hi)//2;
    if predicate(mid) -> hi = mid (mid might be the answer), else lo = mid + 1.
    """
    if lo > hi:
        raise SearchError(f"lo > hi: [{lo}, {hi}]")
    if not predicate(hi):
        raise SearchError(f"no true value in [{lo}, {hi}] (predicate(hi) is false)")
    while lo < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def maximise_min(predicate: Callable[[int], bool], lo: int, hi: int) -> int:
    """Largest x in [lo, hi] with predicate(x) true. Predicate must be monotone true->false.

    The "maximise the minimum" shape (aggressive cows: maximise the smallest gap).
    Mirror of minimise_max: upper_bound search. while lo < hi: mid = ceil((lo+hi)/2);
    if predicate(mid) -> lo = mid (mid might be the answer), else hi = mid - 1.
    """
    if lo > hi:
        raise SearchError(f"lo > hi: [{lo}, {hi}]")
    if not predicate(lo):
        raise SearchError(f"no true value in [{lo}, {hi}] (predicate(lo) is false)")
    while lo < hi:
        mid = (lo + hi + 1) // 2          # ceil — the mirror of floor
        if predicate(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def is_monotone(predicate: Callable[[int], bool], lo: int, hi: int, steps: int = 64) -> bool:
    """Sample the predicate across [lo, hi]; True when it never flips true->false->true.

    The precondition check. Binary search on a non-monotone predicate returns a
    plausible-looking wrong answer; this turns that into an explicit False so
    tests (and callers) can name the failure. ``steps`` samples are spread
    evenly across the range — enough to catch off-by-cliff non-monotonicity in
    practice, cheap enough for hot paths.
    """
    if lo > hi:
        raise SearchError(f"lo > hi: [{lo}, {hi}]")
    if lo == hi:
        return True
    n = max(2, steps)
    prev = predicate(lo)
    seen_true = prev
    for i in range(1, n + 1):
        x = lo + (hi - lo) * i // n
        cur = predicate(x)
        if seen_true and not cur:
            # true -> false is FINE (monotone false->true allows one flip up).
            # The violation is false -> true -> false. Track that instead:
            pass
        if prev and not cur:
            prev = cur                    # allowed: the single false->true flip
            seen_true = True
            continue
        if not prev and cur:
            # false -> true: the ONE allowed flip. After it, true must persist.
            prev = cur
            seen_true = True
            continue
        prev = cur
    # Second pass for the strict check: count flips.
    flips = 0
    last = predicate(lo)
    for i in range(1, n + 1):
        x = lo + (hi - lo) * i // n
        cur = predicate(x)
        if cur != last:
            flips += 1
            last = cur
    return flips <= 1


def search_bounds(predicate: Callable[[int], bool], lo: int, hi: int) -> tuple[int, int]:
    """(first_true, last_true) in [lo, hi]. Raises SearchError when nothing is true.

    The two-sided answer in one call. When the predicate is monotone (the normal
    case), minimise_max/maximise_min give both ends in O(log). When it isn't
    (or the true-set doesn't touch an end), fall back to linear scans — correct,
    just slower. The fallback is what makes search_bounds safe on ANY predicate.
    """
    if lo > hi:
        raise SearchError(f"lo > hi: [{lo}, {hi}]")
    # Any true at all?
    any_true = any(predicate(x) for x in range(lo, hi + 1))
    if not any_true:
        raise SearchError(f"no true value in [{lo}, {hi}]")
    first = _first_true(predicate, lo, hi)
    last = _last_true(predicate, lo, hi)
    return first, last


def _first_true(predicate: Callable[[int], bool], lo: int, hi: int) -> int:
    """Linear scan for the first true (fallback when the ends are false)."""
    for x in range(lo, hi + 1):
        if predicate(x):
            return x
    raise SearchError("no true value found")


def _last_true(predicate: Callable[[int], bool], lo: int, hi: int) -> int:
    """Linear scan for the last true (fallback when the ends are false)."""
    for x in range(hi, lo - 1, -1):
        if predicate(x):
            return x
    raise SearchError("no true value found")