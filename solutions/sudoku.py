"""Sudoku solver — constraint-propagation backtracking with MRV ordering.

The board is an 81-character string (or a list of 81 entries) where '.' marks
an empty cell and '1'-'9' a filled one. Solving is classic backtracking, but
two upgrades make it fast enough to feel instant even on hard puzzles:

  - Bitmask candidates: each row, column, and 3×3 box keeps an integer mask of
    which digits are still available. Placing a digit ORs its bit into all
    three masks; undoing XORs it back out. Candidate enumeration is then just
    "iterate the set bits of the mask" — no scanning nine values per cell.

  - MRV (minimum remaining values): instead of filling cells in board order,
    each step picks the empty cell with the FEWEST candidates and recurses on
    it. Cells forced to a single digit get filled first, which prunes huge
    subtrees before they are ever explored. This is what separates "solves the
    NYT hard puzzle in milliseconds" from "solves it in seconds".

Public surface:

  - solve_sudoku(board): mutate-and-return; raises SudokuError on contradictions
    (no candidate for some cell) — an unsolvable board is an error, not a None
  - is_valid(board): full-board validity check (rows, columns, boxes complete
    and consistent) for finished boards
  - count_solutions(board, limit): how many completions exist, stopping at
    ``limit`` — used by tests to pin known puzzle counts

Time: exponential worst case, milliseconds in practice with MRV. Space O(81).
"""

__all__ = ["solve_sudoku", "is_valid", "count_solutions", "SudokuError"]


class SudokuError(ValueError):
    """Raised when a board is inconsistent or has no completion."""


_FULL = 0x1FF  # bits 0..8 set = digits 1..9 all AVAILABLE (set = free)


def _boxes_of(index: int) -> tuple[int, int, int]:
    """(row, col, box) for cell index; box index is row//3 * 3 + col//3."""
    r, c = divmod(index, 9)
    return r, c, (r // 3) * 3 + c // 3


def _parse(board: str | list[str]) -> tuple[list[int], list[int], list[int]]:
    """Parse a board string into (cells, row_masks, col_masks, box_masks).

    Returns the cell digits (0 = empty) plus three lists of nine masks each.
    Masks use the "set bit = digit still available" convention: placing a
    digit CLEARS its bit in all three units. A duplicate digit in any
    row/col/box raises SudokuError — the board was never valid to begin with.
    """
    if isinstance(board, str):
        chars = list(board)
    else:
        chars = list(board)
    if len(chars) != 81:
        raise SudokuError(f"board must have 81 cells, got {len(chars)}")
    cells = [0] * 81
    rows = [_FULL] * 9
    cols = [_FULL] * 9
    boxes = [_FULL] * 9
    for i, ch in enumerate(chars):
        if ch == ".":
            continue
        if not ("1" <= ch <= "9"):
            raise SudokuError(f"cell {i}: bad character {ch!r}")
        d = int(ch) - 1
        bit = 1 << d
        r, c, b = _boxes_of(i)
        for mask_list, k in ((rows, r), (cols, c), (boxes, b)):
            if not mask_list[k] & bit:
                raise SudokuError(f"duplicate {ch} in unit at cell {i}")
            mask_list[k] &= ~bit  # digit used: clear its available bit
        cells[i] = d + 1
    return cells, rows, cols, boxes


def _candidates(cells: list[int], rows: list[int], cols: list[int], boxes: list[int]) -> list[int]:
    """Candidate digit lists for every empty cell (filled cells get []).

    A digit is a candidate when it is available in ALL THREE units at once —
    the intersection of the three available masks, i.e. ``rows[r] & cols[c] &
    boxes[b]``. (OR-ing them would union the free sets and over-count.)
    """
    out = []
    for i in range(81):
        if cells[i]:
            out.append([])
            continue
        r, c, b = _boxes_of(i)
        avail = rows[r] & cols[c] & boxes[b]
        out.append([d for d in range(9) if avail & (1 << d)])
    return out


def _solve(cells, rows, cols, boxes, candidates):
    """Shared backtracking core; yields completed boards (lists of digits).

    Each level: pick the empty cell with the fewest candidates (MRV), try each
    candidate in turn, propagate the new digit into the three unit masks and
    re-narrow every affected cell's candidate list, recurse, then restore all
    of it. Candidate lists are snapshotted before recursion and restored
    wholesale on the way out — simpler than incremental undo and fast enough
    at 81 cells.
    """
    best = -1
    best_cands = None
    for i in range(81):
        if cells[i] == 0:
            cands = candidates[i]
            if not cands:
                return  # contradiction: no digit fits here
            if best_cands is None or len(cands) < len(best_cands):
                best, best_cands = i, cands
    if best == -1:
        yield list(cells)  # every cell filled — a complete solution
        return
    r, c, b = _boxes_of(best)
    for d in best_cands:
        bit = 1 << d
        cells[best] = d + 1
        rows[r] &= ~bit   # digit used: clear its available bit
        cols[c] &= ~bit
        boxes[b] &= ~bit
        saved = [list(cand) for cand in candidates]
        for j in range(81):
            if cells[j] == 0:
                rj, cj, bj = _boxes_of(j)
                avail = rows[rj] & cols[cj] & boxes[bj]
                candidates[j] = [x for x in range(9) if avail & (1 << x)]
        yield from _solve(cells, rows, cols, boxes, candidates)
        cells[best] = 0
        rows[r] |= bit    # undo: digit available again
        cols[c] |= bit
        boxes[b] |= bit
        for j in range(81):
            candidates[j] = saved[j]


def solve_sudoku(board: str | list[str]) -> list[str]:
    """Solve the board, returning it as a list of 81 characters.

    Raises :class:`SudokuError` when the board is malformed, already
    inconsistent, or has no completion. MRV ordering means forced cells are
    filled before guessing, so well-formed puzzles solve without backtracking
    at all in the common case.

    Ambiguity is NOT an error here — a board with several completions solves
    to the first one found (search order). Use :func:`count_solutions` when
    you need to know whether the completion is unique.
    """
    cells, rows, cols, boxes = _parse(board)
    candidates = _candidates(cells, rows, cols, boxes)
    for i in range(81):
        if cells[i] == 0 and not candidates[i]:
            raise SudokuError(f"cell {i}: no candidate digit fits")
    for solution in _solve(cells, rows, cols, boxes, candidates):
        return [str(d) if d else "." for d in solution]
    raise SudokuError("board has no completion")


def is_valid(board: str | list[str]) -> bool:
    """True when every filled row, column, and box holds distinct digits.

    A *complete* valid board has all nine digits in each unit; this checker
    only enforces "no duplicates within a unit", so partially-filled boards
    pass too. Use it to sanity-check solved output or hand-written boards.
    """
    try:
        cells, _, _, _ = _parse(board)
    except SudokuError:
        return False

    def unit_ok(digits: list[int]) -> bool:
        filled = [d for d in digits if d]
        return len(set(filled)) == len(filled)

    rows_ok = all(unit_ok(cells[r * 9 : (r + 1) * 9]) for r in range(9))
    cols_ok = all(unit_ok([cells[c + 9 * r] for r in range(9)]) for c in range(9))
    boxes_ok = all(
        unit_ok([cells[br * 27 + bc + 9 * rr] for rr in range(3) for bc in range(3)])
        for br in range(3)
        for bc in range(3)
    )
    return rows_ok and cols_ok and boxes_ok


def count_solutions(board: str | list[str], limit: int = 100) -> int:
    """Number of completions, stopping once ``limit`` is reached.

    Tests use this to pin "this puzzle has exactly one solution" and
    "this partial board has several". The limit keeps ambiguous boards cheap.
    """
    cells, rows, cols, boxes = _parse(board)
    candidates = _candidates(cells, rows, cols, boxes)
    count = 0
    for _ in _solve(cells, rows, cols, boxes, candidates):
        count += 1
        if count >= limit:
            break
    return count