"""Twenty-Four Game checker (interval DP over operand subsets).

Given a list of numbers, decide whether some arrangement of them together
with +, -, *, / reaches exactly 24.  Each number is used exactly once and
the arithmetic is ordinary left-associative-by-parentheses: any binary tree
whose leaves are the numbers is legal.

The classic formulation (four numbers, e.g. [1, 5, 5, 5] -> (5 - 1/5) * 5)
is exponential to brute force: pick two operands, an operator, replace them
by the result, recurse.  The interval-DP reading of the same search — the
one this module keeps — is that a solution's top-level operation partitions
the operands into a left subset and its complement, so the state is a subset
mask: every value a given subset can be evaluated to using exactly the
numbers in it.  Filling subsets by increasing size settles every sub-subset
before its parent reads it (the CYK / matrix-chain flavour of interval DP),
and each state only ever merges values from strictly smaller subsets, so
there is no cycle.  Contiguous-span DP would be wrong here because operands
may be reordered freely — [1, 5, 5, 5] needs the non-contiguous pairing
(5 - 1/5) * 5, which no span decomposition can express.

Division by zero is simply infeasible (the pair is skipped) rather than an
error, since the question is existence of *some* legal expression.  Floats
are compared with a tolerance: intermediate quotients are rarely exact in
binary, and two expressions that are mathematically equal can differ in
their last ulps.

  - twenty_four_solves(numbers): True when some expression hits 24
  - twenty_four_values(numbers): the set of all reachable values (diagnostic)
  - twenty_four_brute(numbers): reference by exhaustive pair-reduction

Time O(3^n * V^2) roughly (V = distinct values per subset), space O(2^n * n)
states — fine for n <= 8, which is every case the tests use.
"""

__all__ = [
    "twenty_four_solves",
    "twenty_four_values",
    "twenty_four_brute",
]

_EPS = 1e-6


def _close(a: float, b: float) -> bool:
    """Tolerance equality: exact match first, then a relative band."""
    if a == b:
        return True
    denom = max(abs(a), abs(b))
    if denom == 0.0:
        return False
    return abs(a - b) / denom < _EPS


def _merge(values: set[float]) -> list[float]:
    """Collapse near-duplicates so mathematically-equal paths share an entry.

    Keeps the first value of each equivalence class (ordered by value) and
    drops any later one within the relative tolerance of an earlier — without
    rounding, which would push a value like 8/(3-8/3) = 23.999…999 a hair
    *further* from 24 and break the tolerance check downstream.  Returns a
    list (a set of floats with tolerance-dedup isn't well defined).
    """
    out: list[float] = []
    for v in sorted(values):
        if not any(_close(v, u) for u in out):
            out.append(v)
    return out


def twenty_four_solves(numbers: list[float]) -> bool:
    """True when some expression over ``numbers`` (each used once) equals 24.

    Operands may be reordered freely; operators are +, -, *, / with full
    parenthesization.  Division by zero is infeasible, not an error.  A
    single operand is solvable only if it is already 24 (no operation to
    apply), and an empty list is False — nothing to build an expression
    from.  Values are compared within a relative tolerance (see module
    docstring) since intermediate quotients are rarely exact in binary.

    The DP is indexed by subset mask: ``reachable[mask]`` is the value set
    that operand subset can be evaluated to using each of its numbers
    exactly once.  A subset's values come from splitting it into a proper
    sub-subset and its complement, then combining one value from each side
    with every operator.  Subsets fill by increasing size so every sub-
    subset is settled first — the CYK / interval-DP order matrix_chain.py
    uses (with subsets instead of contiguous spans, because operands may be
    reordered).  Near-equal values are merged with a tolerance (not rounded)
    so mathematically-identical paths share an entry without drifting away
    from 24.
    """
    n = len(numbers)
    if n == 0:
        return False
    nums = [float(x) for x in numbers]
    if n == 1:
        return _close(nums[0], 24.0)

    reachable: dict[int, list[float]] = {}
    for mask in range(1 << n):
        if bin(mask).count("1") == 1:
            i = mask.bit_length() - 1
            reachable[mask] = [nums[i]]
    for size in range(2, n + 1):                 # subset size
        for mask in range(1 << n):
            if bin(mask).count("1") != size or mask in reachable:
                continue
            vals: set[float] = set()
            sub = (mask - 1) & mask               # iterate proper non-empty subsets
            while sub:
                comp = mask ^ sub                 # complement within the mask
                if comp and sub in reachable and comp in reachable:
                    for a in reachable[sub]:
                        for b in reachable[comp]:
                            vals.add(a + b)
                            vals.add(a - b)
                            vals.add(b - a)
                            vals.add(a * b)
                            if b != 0.0:
                                vals.add(a / b)
                sub = (sub - 1) & mask
            reachable[mask] = _merge(vals)
    full = (1 << n) - 1
    return any(_close(v, 24.0) for v in reachable[full])


def twenty_four_values(numbers: list[float]) -> set[float]:
    """The set of all values reachable from ``numbers`` (each used once).

    Same subset DP as :func:`twenty_four_solves`, but returns the full value
    set for the whole operand list instead of testing it against 24 — handy
    for a diagnostic (e.g. asserting 24 is *not* in the set for an unsolvable
    hand) and for cross-checking the solver.  An empty list returns an empty
    set; a single operand returns that operand's value.  Near-equal values
    are merged with a tolerance rather than rounded (see
    :func:`twenty_four_solves`), so the result stays honest to the check.
    """
    n = len(numbers)
    if n == 0:
        return set()
    nums = [float(x) for x in numbers]
    reachable: dict[int, list[float]] = {}
    for mask in range(1 << n):
        if bin(mask).count("1") == 1:
            i = mask.bit_length() - 1
            reachable[mask] = [nums[i]]
    for size in range(2, n + 1):
        for mask in range(1 << n):
            if bin(mask).count("1") != size or mask in reachable:
                continue
            vals: set[float] = set()
            sub = (mask - 1) & mask
            while sub:
                comp = mask ^ sub
                if comp and sub in reachable and comp in reachable:
                    for a in reachable[sub]:
                        for b in reachable[comp]:
                            vals.add(a + b)
                            vals.add(a - b)
                            vals.add(b - a)
                            vals.add(a * b)
                            if b != 0.0:
                                vals.add(a / b)
                sub = (sub - 1) & mask
            reachable[mask] = _merge(vals)
    return set(reachable[(1 << n) - 1])


def twenty_four_brute(numbers: list[float]) -> bool:
    """Reference solver by exhaustive pair-reduction.

    Recursively pick an unordered pair of operands (by index), replace them
    with each operator's result, and recurse on the shortened list; a single
    operand is a solution iff it is 24.  This works in multiset space (order
    irrelevant) with no memoization, so it is a genuinely independent check
    on the memoized subset DP: if the two ever disagree on a hand, one of
    them has a structural assumption that is wrong.  O(n! * 4^(n-1)) — the
    tests keep n <= 4 to stay in budget, which is every real twenty-four hand.
    Division by zero is skipped (infeasible), matching :func:`twenty_four_solves`.
    """
    if not numbers:
        return False

    def can(ops: list[float]) -> bool:
        m = len(ops)
        if m == 1:
            return _close(ops[0], 24.0)
        for i in range(m):
            for j in range(i + 1, m):
                a, b = ops[i], ops[j]
                rest = [ops[t] for t in range(m) if t != i and t != j]
                results = [a + b, a - b, b - a, a * b]
                if b != 0.0:
                    results.append(a / b)
                if a != 0.0:
                    results.append(b / a)
                for result in results:
                    if can(rest + [result]):
                        return True
        return False

    return can([float(x) for x in numbers])
