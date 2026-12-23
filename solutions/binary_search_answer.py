"""Binary search on answers — the monotone-predicate template.

Some problems have no obvious sorted array to bisect, but the *answer space*
is monotone: if some value x satisfies the predicate P, then every value beyond
it (in the satisfying direction) does too. "Minimum capacity to ship in D
days", "minimum speed to finish on time", "largest x with property P" — all
the same shape. This module pins that template down once, cleanly:

  - ``binary_search_min(lo, hi, pred)``: smallest x in [lo, hi] with
    pred(x) True (pred must be monotone: False...False, True...True). Raises
    ValueError when nothing satisfies it.
  - ``binary_search_max(lo, hi, pred)``: largest x with pred(x) True
    (monotone the other way: True...True, False...False).

Both are the classic ``while lo < hi`` halving loop — mid rounded down, the
boundary moved to mid or mid+1 depending on which side the predicate points.
The tests cross-check against ``bisect`` on synthetic monotone predicates and
against brute scans on small ranges.

Why bother when bisect exists? Because bisect needs a *list*; the answer-space
template works on any monotone predicate over integers, floats, or even
comparables — and getting the boundary direction right (mid vs mid+1, < vs <=)
is where hand-rolled versions usually break. Pinning it here means every
future "binary search on the answer" problem reuses tested code.

Time O(log(hi - lo)) predicate evaluations, space O(1).
"""

from __future__ import annotations

from typing import Callable

__all__ = ["binary_search_min", "binary_search_max"]


def binary_search_min(lo: int, hi: int, pred: Callable[[int], bool]) -> int:
    """Smallest x in [lo, hi] with ``pred(x)`` True; pred must be monotone.

    Monotone means: once pred flips to True it stays True for all larger x.
    The loop maintains the invariant "the answer is in [lo, hi]": when
    pred(mid) holds, mid could be the answer (keep it as the new hi); when it
    fails, the answer is strictly right of mid. Raises ValueError when pred(hi)
    is False — no satisfying value exists in the range.
    """
    if lo > hi:
        raise ValueError("empty range")
    if not pred(hi):
        raise ValueError("no value in range satisfies the predicate")
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid          # mid is a candidate answer; keep it
        else:
            lo = mid + 1      # mid fails; answer is to the right
    return lo


def binary_search_max(lo: int, hi: int, pred: Callable[[int], bool]) -> int:
    """Largest x in [lo, hi] with ``pred(x)`` True; monotone True-then-False.

    Mirror of :func:`binary_search_min`: when pred(mid) holds, the answer is
    mid or beyond (lo = mid); when it fails, everything right of mid fails too
    (hi = mid - 1). Raises ValueError when pred(lo) is False.
    """
    if lo > hi:
        raise ValueError("empty range")
    if not pred(lo):
        raise ValueError("no value in range satisfies the predicate")
    while lo < hi:
        mid = (lo + hi + 1) // 2   # round UP: mid is a candidate for lo
        if pred(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo