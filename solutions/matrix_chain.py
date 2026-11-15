"""Matrix Chain Multiplication (CLRS 15.2 / CYK-style interval DP).

Given the dimensions of a sequence of matrices A1..An, where Ai has shape
(p[i-1] x p[i]), find the parenthesization that minimizes the total number
of scalar multiplications.  Two matrices of shape (a x b) and (b x c) cost
a*b*c to multiply, so a split at k between i and j costs

    m[i][j] = m[i][k] + m[k+1][j] + p[i-1]*p[k]*p[j]

and the answer is the min over every legal k.  Sub-chains are strictly
smaller than their parent, so filling the table by increasing chain length
(bottom-up) settles every state before it is read — the CYK / optimal-binary-
tree flavour of interval DP.  ``split`` records the minimizing k for each
(i, j); walking it from (1, n) back to single matrices recovers one optimal
parenthesization, exactly the way the LCS module walks its table backward.

  - matrix_chain_min_mult(dims): fewest scalar multiplications needed
  - matrix_chain_parenthesize(dims): one optimal parenthesization as a string
  - matrix_chain_brute(dims): exhaustive split reference (2^(n-1) trees)

Time O(n^3), space O(n^2) for the table.  A single matrix is the empty
product: zero multiplications, and its "parenthesization" is just the name.
"""

__all__ = [
    "matrix_chain_min_mult",
    "matrix_chain_parenthesize",
    "matrix_chain_brute",
]


def matrix_chain_min_mult(dims: list[int]) -> int:
    """Fewest scalar multiplications to compute the product of n matrices.

    ``dims`` has n+1 entries: matrix i has shape dims[i-1] x dims[i].
    Returns 0 for a single matrix (nothing to multiply).  Raises
    ``ValueError`` when a dimension is not positive, since a zero-width
    matrix makes the cost formula degenerate.

    The DP is indexed by the chain's start and end (1-based, inclusive):
    m[i][j] = min over k in [i, j) of m[i][k] + m[k+1][j] + p[i-1]*p[k]*p[j].
    Chains are filled by increasing length so every sub-chain is settled.
    """
    n = len(dims) - 1
    if any(p <= 0 for p in dims):
        raise ValueError("all dimensions must be positive")
    if n <= 1:
        return 0
    m = [[0] * (n + 1) for _ in range(n + 1)]
    for length in range(2, n + 1):          # chain length
        for i in range(1, n - length + 2):  # start index
            j = i + length - 1              # end index
            best = None
            for k in range(i, j):           # split point
                cost = m[i][k] + m[k + 1][j] + dims[i - 1] * dims[k] * dims[j]
                if best is None or cost < best:
                    best = cost
            m[i][j] = best
    return m[1][n]


def matrix_chain_parenthesize(dims: list[int]) -> str:
    """One optimal parenthesization, e.g. ``((A1(A2A3))A4)``.

    Re-fills the cost table and records, for every chain (i, j), the first
    k attaining the minimum — ties therefore break toward the leftmost
    split, which keeps the output deterministic.  The string is then built
    by walking ``split`` from the full chain: a single matrix is just its
    name, a longer chain becomes ``(left right)`` with each side resolved
    recursively.  The walk visits exactly n-1 internal nodes, so it runs in
    O(n) once the table exists (the O(n^3) fill dominates).

    Raises ``ValueError`` for the same degenerate inputs as
    :func:`matrix_chain_min_mult`.
    """
    n = len(dims) - 1
    if any(p <= 0 for p in dims):
        raise ValueError("all dimensions must be positive")
    if n <= 1:
        return "A1"
    m = [[0] * (n + 1) for _ in range(n + 1)]
    split = [[0] * (n + 1) for _ in range(n + 1)]
    for length in range(2, n + 1):
        for i in range(1, n - length + 2):
            j = i + length - 1
            best_cost, best_k = None, i
            for k in range(i, j):
                cost = m[i][k] + m[k + 1][j] + dims[i - 1] * dims[k] * dims[j]
                if best_cost is None or cost < best_cost:
                    best_cost, best_k = cost, k
            m[i][j], split[i][j] = best_cost, best_k

    def build(i: int, j: int) -> str:
        if i == j:
            return f"A{i}"
        k = split[i][j]
        left = build(i, k)
        right = build(k + 1, j)
        # every composite sub-expression is parenthesized (CLRS style); the
        # top-level call drops the outer pair since nothing surrounds it
        inner = f"{left}{right}"
        return inner if (i, j) == (1, n) else f"({inner})"

    return build(1, n)


def matrix_chain_brute(dims: list[int]) -> int:
    """Reference cost by exhaustive enumeration of all parenthesizations.

    There are Catalan(n-1) ways to parenthesize n matrices; this explores
    every one recursively — a chain of i..j either splits at some k and the
    two sides are multiplied in any legal way, or (for a single matrix)
    costs zero.  O(2^n * poly(n)) — fine for the small orders the tests use,
    useless beyond a dozen matrices.  Ties keep the first split found (left
    to right), matching :func:`matrix_chain_parenthesize`'s leftmost tie
    break on the inputs the tests check.
    """
    n = len(dims) - 1
    if any(p <= 0 for p in dims):
        raise ValueError("all dimensions must be positive")
    if n <= 1:
        return 0

    def min_cost(i: int, j: int) -> int:
        if i == j:
            return 0
        return min(
            min_cost(i, k) + min_cost(k + 1, j) + dims[i - 1] * dims[k] * dims[j]
            for k in range(i, j)
        )

    return min_cost(1, n)


def matrix_chain_parenthesize_brute(dims: list[int]) -> str:
    """One optimal parenthesization by exhaustive search (reference).

    Same recursion as :func:`matrix_chain_brute` but returns the string of
    the first (leftmost-split) minimum.  Used to pin that the DP walk's
    tie-breaking matches brute force on small random orders.
    """
    n = len(dims) - 1
    if any(p <= 0 for p in dims):
        raise ValueError("all dimensions must be positive")
    if n <= 1:
        return "A1"

    def best(i: int, j: int) -> tuple[int, str]:
        if i == j:
            return 0, f"A{i}"
        candidates = []
        for k in range(i, j):
            lc, ls = best(i, k)
            rc, rs = best(k + 1, j)
            cost = lc + rc + dims[i - 1] * dims[k] * dims[j]
            text = f"{ls}{rs}" if (i, j) == (1, n) else f"({ls}{rs})"
            candidates.append((cost, text))
        return min(candidates)

    return best(1, n)[1]
