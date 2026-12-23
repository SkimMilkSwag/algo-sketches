"""Bitboard chess — knight tours and attack maps on 8x8 boards.

Chess move generation as BITBOARD arithmetic: the 64 squares are bits of a
64-bit integer, and moves are shifts/masks instead of loops over coordinates.
The classic puzzles where bitboards earn their keep:

  - ``knight_attacks(square)``: the attack map for a knight on ``square`` —
    which squares it covers. Computed by shifting a single-bit square through
    the knight's eight (dx, dy) offsets and masking to the board. O(1).

  - ``knight_tour(start, limit)``: backtracking knight's tour from ``start``,
    visiting every square exactly once (open tour — no requirement to return).
    Returns the first complete tour found as a list of squares, or None when
    no tour exists from that start. Warnsdorff-style move ordering (fewest
    onward moves first) makes the search tractable; without it, naive
    backtracking on 8x8 takes minutes.

  - ``board_bits(squares)`` / ``squares_of(bits)``: convert between lists of
    squares and bitboards — the representation helpers everything uses.

  - ``knight_distance(a, b)``: Chebyshev-style knight metric via BFS on the
    attack graph — the minimum number of knight moves between two squares.
    O(64) per query.

Why bitboards: ``knight_attacks(0)`` is ONE shift-or-mask expression, and
tour move-generation becomes "attack map AND not-visited" — a single AND.
The coordinate-loop version is 10x the code for the same answer.

Public surface: knight_attacks, knight_tour, board_bits, squares_of,
knight_distance, BitboardError. Squares are 0..63 (0 = a1, rank-major:
square = rank * 8 + file).

Time O(1) per attack map; tour is exponential worst case (Warnsdorff-ordered).
"""

from __future__ import annotations

__all__ = [
    "knight_attacks",
    "knight_tour",
    "board_bits",
    "squares_of",
    "knight_distance",
    "BitboardError",
]

# Knight offsets as (file, rank) deltas.
_KNIGHT_OFFSETS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


class BitboardError(ValueError):
    """Bad square: outside 0..63."""


def _check_square(square: int) -> None:
    if not 0 <= square < 64:
        raise BitboardError(f"square {square} out of range [0, 64)")


def knight_attacks(square: int) -> int:
    """Bitboard of squares a knight on ``square`` attacks. O(1).

    Shifts the single-bit square through each (dx, dy) offset; out-of-board
    shifts fall off the 64-bit edge naturally (Python ints don't wrap, so we
    mask per-offset by checking file/rank bounds instead).
    """
    _check_square(square)
    file_ = square % 8
    rank = square // 8
    bits = 0
    for df, dr in _KNIGHT_OFFSETS:
        nf, nr = file_ + df, rank + dr
        if 0 <= nf < 8 and 0 <= nr < 8:
            bits |= 1 << (nr * 8 + nf)
    return bits


def board_bits(squares: list[int]) -> int:
    """List of squares -> bitboard (OR of single bits). O(n)."""
    bits = 0
    for s in squares:
        _check_square(s)
        bits |= 1 << s
    return bits


def squares_of(bits: int) -> list[int]:
    """Bitboard -> sorted list of set-square indices. O(64)."""
    out: list[int] = []
    for s in range(64):
        if (bits >> s) & 1:
            out.append(s)
    return out


def knight_tour(start: int, limit: int = 1) -> list[int] | None:
    """Knight's tour from ``start`` visiting all 64 squares. Warnsdorff-ordered DFS.

    Returns the first complete tour (list of 64 squares) or None. Move ordering
    tries the square with FEWEST onward moves first (Warnsdorff's rule) — that
    heuristic turns an minutes-long search into milliseconds on 8x8. ``limit``
    caps how many tours to collect (1 = first only; more for tests).
    """
    _check_square(start)
    target = (1 << 64) - 1                    # all squares visited
    tours: list[list[int]] = []
    path: list[int] = [start]
    visited = 1 << start

    def onward_moves(sq: int, vis: int) -> int:
        """Count unvisited squares the knight on sq can reach (popcount of AND)."""
        attacks = knight_attacks(sq) & ~vis & target
        return bin(attacks).count("1")

    def dfs(sq: int, vis: int, depth: int) -> bool:
        if depth == 64:
            tours.append(path[:])
            return len(tours) >= limit
        # Order candidate moves by fewest onward moves (Warnsdorff).
        candidates = []
        attacks = knight_attacks(sq) & ~vis & target
        while attacks:
            low = attacks & -attacks           # lowest set bit
            cand = low.bit_length() - 1
            candidates.append((onward_moves(cand, vis | low), cand, low))
            attacks ^= low
        candidates.sort()
        for _, cand, low in candidates:
            path.append(cand)
            if dfs(cand, vis | low, depth + 1):
                return True
            path.pop()
        return False

    dfs(start, visited, 1)
    return tours[0] if tours else None


def knight_distance(a: int, b: int) -> int:
    """Minimum knight moves between squares ``a`` and ``b``. BFS on the attack graph. O(64)."""
    _check_square(a)
    _check_square(b)
    if a == b:
        return 0
    from collections import deque

    dist = {a: 0}
    queue = deque([a])
    while queue:
        cur = queue.popleft()
        d = dist[cur]
        attacks = knight_attacks(cur)
        sq = attacks
        while sq:
            low = sq & -sq
            nxt = low.bit_length() - 1
            sq ^= low
            if nxt == b:
                return d + 1
            if nxt not in dist:
                dist[nxt] = d + 1
                queue.append(nxt)
    return -1                                  # unreachable (can't happen on 8x8)