"""Matrix determinant and inverse — Gauss-Jordan with partial pivoting.

Linear algebra without numpy: the two operations every "real" algorithm repo
eventually needs, implemented on plain lists of floats.

  - ``determinant(matrix)``: Gaussian elimination with PARTIAL PIVOTING (swap
    in the row with the largest absolute value in the pivot column before
    eliminating — without it, a zero pivot kills the computation and tiny
    pivots amplify rounding error). The determinant is the product of diagonal
    entries times the sign of the permutation. O(n^3).

  - ``inverse(matrix)``: Gauss-Jordan on the augmented [A | I] — eliminate the
    left side to identity while the right side becomes A^-1. Singular matrices
    raise InverseError (zero pivot column after pivoting = no inverse).

  - ``matmul(a, b)`` and ``identity(n)``: the helpers inverse() is checked
    against — A @ A^-1 must be I within tolerance. That round-trip is the
    honest test: a wrong elimination shows up as a non-identity product.

Why partial pivoting matters (the teaching point): the classic no-pivot
Gaussian elimination fails on [[0, 1], [1, 0]] (zero pivot) and loses ~half
its digits on ill-conditioned matrices. Pivoting fixes both. Tests pin the
zero-pivot case explicitly.

Public surface: determinant, inverse, matmul, identity, transpose,
InverseError. Matrices are list[list[float]]; all rows must be equal length.

Time O(n^3) per op. Space O(n^2).
"""

from __future__ import annotations

__all__ = ["determinant", "inverse", "matmul", "identity", "transpose", "InverseError"]


class InverseError(ValueError):
    """Singular matrix (no inverse) or ragged input."""


def _validate(matrix: list[list[float]]) -> int:
    n = len(matrix)
    for row in matrix:
        if len(row) != n:
            raise InverseError(f"ragged matrix: row lengths differ from {n}")
    return n


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix product A @ B. O(n^3). Raises InverseError on shape mismatch."""
    n = len(a)
    if not a or len(b) != n or any(len(r) != len(b[0]) for r in b):
        raise InverseError("shape mismatch")
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def transpose(m: list[list[float]]) -> list[list[float]]:
    """Transpose. O(n^2)."""
    return [list(col) for col in zip(*m)] if m and m[0] else []


def identity(n: int) -> list[list[float]]:
    """n x n identity matrix."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def determinant(matrix: list[list[float]]) -> float:
    """Determinant via Gaussian elimination with partial pivoting. O(n^3).

    Pivoting strategy: before eliminating column k, swap in the row with the
    largest |value| in that column (track the swap's parity for the sign).
    A zero pivot column after all swaps means singular -> determinant 0.
    """
    n = _validate(matrix)
    if n == 0:
        return 1.0                                   # empty matrix: det = 1 by convention
    m = [row[:] for row in matrix]                   # work on a copy
    sign = 1.0
    for k in range(n):
        # Partial pivot: find the largest absolute value in column k at/below row k.
        pivot = max(range(k, n), key=lambda r: abs(m[r][k]))
        if abs(m[pivot][k]) < 1e-15:
            return 0.0                               # singular column
        if pivot != k:
            m[k], m[pivot] = m[pivot], m[k]
            sign = -sign
        # Eliminate below the pivot.
        piv = m[k][k]
        for r in range(k + 1, n):
            factor = m[r][k] / piv
            if factor:
                for c in range(k, n):
                    m[r][c] -= factor * m[k][c]
    det = sign
    for k in range(n):
        det *= m[k][k]
    return det


def inverse(matrix: list[list[float]]) -> list[list[float]]:
    """Matrix inverse via Gauss-Jordan on [A | I]. O(n^3). Raises on singular.

    Each column k: pivot (partial pivoting), normalise the pivot row, eliminate
    k from ALL other rows. When the left side reaches identity, the right side
    is A^-1. A zero pivot column means singular — InverseError.
    """
    n = _validate(matrix)
    if n == 0:
        return []
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda r: abs(aug[r][k]))
        if abs(aug[pivot][k]) < 1e-15:
            raise InverseError("singular matrix — no inverse")
        if pivot != k:
            aug[k], aug[pivot] = aug[pivot], aug[k]
        piv = aug[k][k]
        aug[k] = [v / piv for v in aug[k]]           # normalise the pivot row
        for r in range(n):
            if r == k:
                continue
            factor = aug[r][k]
            if factor:
                aug[r] = [a - factor * b for a, b in zip(aug[r], aug[k])]
    return [row[n:] for row in aug]