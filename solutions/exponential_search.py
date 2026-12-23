"""Exponential (galloping) search — unbounded ranges, bisect cross-checked.

Binary search needs a known range. Galloping search doesn't: when you only know
"the answer is somewhere above 0" (or below), you EXPAND the upper bound by
doubling (1, 2, 4, 8, ...) until it overshoots, then binary-search inside the
bracketed window. O(log(answer)) instead of O(log(range)) — matters when the
range is unbounded or astronomically wide.

  - ``gallop_find(predicate, lo)``: smallest x >= lo with predicate(x) true.
    Phase 1 doubles the bound from lo until predicate(hi) holds (or lo itself
    satisfies it). Phase 2 binary-searches [lo, hi] for the boundary. The
    classic "exponential search" / "galloping" pattern.

  - ``gallop_find_descending(predicate, hi)``: mirror — largest x <= hi with
    predicate true, doubling DOWNWARD (lo = hi - 1, 2*..., etc.).

  - ``bisect_cross_check(values, target)``: the same boundary question answered
    by bisect_left on a sorted list — the honest reference for random arrays.

Why a separate module: the repo's binary_search.py assumes finite ranges. The
doubling phase is the part people forget, and getting its off-by-one wrong
(missing the case where lo itself already satisfies the predicate) is the
classic bug. Pinned explicitly here.

Public surface: gallop_find, gallop_find_descending, bisect_cross_check,
GallopError. Predicates are Callable[[int], bool] and must be monotone
(false...false, true...true for ascending).

Time O(log(distance to answer)). Space O(1).
"""

from __future__ import annotations

import bisect
from collections.abc import Callable

__all__ = ["gallop_find", "gallop_find_descending", "bisect_cross_check", "GallopError"]


class GallopError(RuntimeError):
    """No answer within the doubling horizon (predicate never true)."""


def gallop_find(predicate: Callable[[int], bool], lo: int = 0) -> int:
    """Smallest x >= lo with predicate(x) true. O(log(answer - lo)).

    Phase 1: test lo; if false, double the bound (lo+1, lo+2, lo+4, ...) until
    the predicate holds — that's the gallop. Phase 2: binary-search the
    bracketed window [lo, hi] for the first true. Raises GallopError when the
    horizon (64 doublings from lo) never satisfies the predicate.

    Note on negative lo: the doubling uses absolute steps from lo, so the
    horizon covers lo + (2^64 - 1) — plenty for any practical answer.
    """
    if predicate(lo):
        return lo                                   # lo itself works — no gallop
    step = 1
    prev = lo
    for _ in range(64):                             # generous doubling horizon
        cur = prev + step
        if predicate(cur):
            return _binary_boundary(predicate, prev, cur)
        prev = cur
        step *= 2
    raise GallopError("predicate never true within the doubling horizon")


def gallop_find_descending(predicate: Callable[[int], bool], hi: int = 0) -> int:
    """Largest x <= hi with predicate(x) true. Mirror of gallop_find. O(log answer).

    Gallops DOWNWARD (hi-1, hi-2, hi-4, ...) then binary-searches the window.
    Raises GallopError when nothing <= hi satisfies the predicate.
    """
    if predicate(hi):
        return hi
    step = 1
    prev = hi
    for _ in range(64):
        cur = prev - step
        if predicate(cur):
            return _binary_boundary_desc(predicate, cur, prev)
        prev = cur
        step *= 2
    raise GallopError("predicate never true within the downward horizon")


def _binary_boundary(predicate: Callable[[int], bool], lo: int, hi: int) -> int:
    """First true in [lo, hi] knowing predicate(lo) is false and predicate(hi) true."""
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _binary_boundary_desc(predicate: Callable[[int], bool], lo: int, hi: int) -> int:
    """Last true in [lo, hi] knowing predicate(lo) true and predicate(hi) false."""
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            lo = mid
        else:
            hi = mid
    return lo


def bisect_cross_check(values: list[int], target: int) -> int:
    """Reference boundary: index where ``target`` would insert (bisect_left).

    For a sorted list, this is the same "first position satisfying a predicate"
    question gallop_find answers — values[i] >= target. The cross-check in
    tests: gallop_find(lambda x: x >= target, 0) == bisect_cross_check on the
    prefix of values below target... precisely, galloping over indices.
    """
    return bisect.bisect_left(values, target)