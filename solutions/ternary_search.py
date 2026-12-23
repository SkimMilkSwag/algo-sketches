"""Ternary search — unimodal function minimisation with golden-section fallback.

Ternary search finds the extremum of a UNIMODAL function (strictly decreasing
then increasing, or vice versa) on an interval. Two variants live here because
they fail differently:

  - ``ternary_search(f, lo, hi, tol)``: the classic two-point probe. Evaluate
    f at lo + (hi-lo)/3 and hi - (hi-lo)/3; discard the third that cannot
    contain the minimum. O(log((hi-lo)/tol)) iterations. The trap: with FLOAT
    intervals the probe points can collapse to the same float once the interval
    is ~1e-8 wide, causing an infinite loop — the iteration cap catches it.

  - ``golden_section(f, lo, hi, tol)``: the faster variant using the golden
    ratio (0.618...). One function evaluation per iteration after the first
    two (the other probe is reused). Same iteration cap. Used as the fallback
    when ternary search stalls on flat regions.

  - ``unimodal_min_brute(f, lo, hi, steps)``: dense sampling reference — finds
    the best sampled point. The cross-check: for a truly unimodal f, both
    searches land within tol of the brute's minimum.

Epsilon tolerance is the real test surface: pin that (a) the result is within
tol of the true minimum on hand-checkable functions (parabolas), (b) flat
regions don't infinite-loop, (c) the iteration cap raises rather than hangs.

Public surface: ternary_search, golden_section, unimodal_min_brute,
TernarySearchError. f: Callable[[float], float]; lo < hi required.

Time O(log((hi-lo)/tol)) iterations, 1-2 evaluations each. Space O(1).
"""

from __future__ import annotations

import math
from collections.abc import Callable

__all__ = ["ternary_search", "golden_section", "unimodal_min_brute", "TernarySearchError"]

_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0   # ~0.618
_MAX_ITER = 400                            # safety cap: float collapse guard


class TernarySearchError(RuntimeError):
    """Iteration cap exceeded (flat region or float collapse) or bad interval."""


def _check_interval(lo: float, hi: float) -> None:
    if not lo < hi:
        raise TernarySearchError(f"need lo < hi, got [{lo}, {hi}]")


def ternary_search(
    f: Callable[[float], float], lo: float, hi: float, tol: float = 1e-9
) -> float:
    """Minimise unimodal ``f`` on [lo, hi] by two-point probing. O(log range).

    Returns the x achieving (approximately) the minimum, within ``tol`` of the
    true minimiser for genuinely unimodal f. Raises TernarySearchError when the
    iteration cap fires — that means the interval stopped shrinking (flat
    region or float precision), not that the answer is wrong.
    """
    _check_interval(lo, hi)
    if tol <= 0:
        raise TernarySearchError(f"tol must be positive, got {tol}")
    for _ in range(_MAX_ITER):
        if hi - lo < tol:
            return (lo + hi) / 2.0
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if f(m1) < f(m2):
            hi = m2          # minimum is in [lo, m2]
        else:
            lo = m1          # minimum is in [m1, hi]
    raise TernarySearchError("iteration cap exceeded — flat region or float collapse")


def golden_section(
    f: Callable[[float], float], lo: float, hi: float, tol: float = 1e-9
) -> float:
    """Minimise unimodal ``f`` using the golden ratio. One eval per iteration.

    Same contract as ternary_search (same error, same tolerance semantics),
    but ~30% fewer function evaluations after warm-up. The fallback for flat
    regions where ternary search's fixed thirds stall.
    """
    _check_interval(lo, hi)
    if tol <= 0:
        raise TernarySearchError(f"tol must be positive, got {tol}")
    inv = 1.0 - _GOLDEN            # ~0.382
    c = hi - _GOLDEN * (hi - lo)   # interior probe 1
    d = lo + _GOLDEN * (hi - lo)   # interior probe 2
    fc, fd = f(c), f(d)
    for _ in range(_MAX_ITER):
        if hi - lo < tol:
            return (lo + hi) / 2.0
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - _GOLDEN * (hi - lo)
            fc = f(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + _GOLDEN * (hi - lo)
            fd = f(d)
    raise TernarySearchError("iteration cap exceeded — flat region or float collapse")


def unimodal_min_brute(
    f: Callable[[float], float], lo: float, hi: float, steps: int = 200_000
) -> float:
    """Reference: sample [lo, hi] densely, return the x with minimum f(x).

    O(steps) evaluations — fine for tests. The cross-check target: on unimodal
    f, both searches must land within tol of this point's f-value.
    """
    _check_interval(lo, hi)
    best_x = lo
    best_y = f(lo)
    step = (hi - lo) / steps
    for i in range(1, steps + 1):
        x = lo + i * step
        y = f(x)
        if y < best_y:
            best_y = y
            best_x = x
    return best_x