"""N-Queens — place ``n`` queens on an n×n board so none attack each other.

Classic backtracking with a bitmask twist: instead of tracking occupied
columns/diagonals in sets, three integer masks do the job.

  - ``cols``   bit j set  -> column j already has a queen
  - ``diag1``  bit (r + c) set -> anti-diagonal occupied
  - ``diag2``  bit (r - c + n - 1) set -> main diagonal occupied

Placing a queen at (row, col) ORs its three bits in; removing it XORs them
back out. A row's free columns are exactly ``~cols & full_mask``, and
``free & -free`` peels off the lowest free bit in O(1) — so the inner loop
never iterates over blocked squares at all. The recursion is "for each free
column in this row, place a queen and recurse to the next row".

Public surface:

  - count_queens(n): number of distinct solutions (n=8 -> 92)
  - solve_queens(n): every solution as a list of column indices per row
    (``[1, 3, 0, 2]`` = queen at column 1 in row 0, etc.)
  - boards_to_strings(boards): render boards as rows of 'Q' and '.' for tests
  - n_queens_brute(n): reference that tries every n^n placement (n <= 8 only)

Time O(n!) worst case (the search tree), space O(n) recursion depth.
"""

__all__ = [
    "count_queens",
    "solve_queens",
    "boards_to_strings",
    "n_queens_brute",
]


def _search(n: int):
    """Shared backtracking core; yields one board (tuple of columns) per solution.

    ``cols`` accumulates occupied columns, ``diag1``/``diag2`` the two diagonal
    families. Each recursion level owns one row; within a row the free columns
    are iterated by repeatedly clearing the lowest set bit of ``free``.

    Diagonal bookkeeping per placement at (row, col) with bit = 1 << col:
      - column mask: ``cols | bit`` — one queen per column, period.
      - anti-diagonal (r + c): ``(diag1 | bit) >> 1`` — r + c grows by one
        each row, so shifting right keeps the current row's diagonal at bit 0.
      - main diagonal (r - c): ``(diag2 | bit) << 1`` — mirrored reasoning;
        r - c also shifts one family-position per row.

    Both diagonal masks start at 0 for row 0 (the initial call passes
    ``diag1 = diag2 = 0``), and each recursive level re-derives them from the
    parent's masks plus the new bit — no absolute coordinates needed.
    """
    full = (1 << n) - 1

    def walk(row: int, cols: int, diag1: int, diag2: int, board: list[int]):
        if row == n:
            yield tuple(board)
            return
        free = full & ~(cols | diag1 | diag2)
        while free:
            bit = free & -free          # lowest free column
            col = bit.bit_length() - 1
            board.append(col)
            yield from walk(
                row + 1,
                cols | bit,
                (diag1 | bit) >> 1,
                (diag2 | bit) << 1,
                board,
            )
            board.pop()
            free &= free - 1            # drop this column, try the next

    yield from walk(0, 0, 0, 0, [])


def count_queens(n: int) -> int:
    """Number of distinct N-Queens placements.

    Known values: n=1 -> 1, n=4 -> 2, n=5 -> 10, n=6 -> 4, n=7 -> 40,
    n=8 -> 92. The bitmask search is fast enough to count all of them in
    milliseconds; the brute reference below exists for small-n cross-checks.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    return sum(1 for _ in _search(n))


def solve_queens(n: int) -> list[tuple[int, ...]]:
    """Every solution as boards: ``board[row] = column`` of that row's queen.

    The empty board (n=0... not allowed, raises) aside, every yielded board has
    exactly one entry per row and no two entries share a row, column, or
    diagonal — the search guarantees it by construction. Order is the search
    order: lexicographic by column index within each row, first-row-first.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    return list(_search(n))


def boards_to_strings(boards: list[tuple[int, ...]]) -> list[list[str]]:
    """Render boards as grids of 'Q' (queen) and '.' (empty) for eyeballing.

    Each board becomes a list of n strings; useful in tests and REPL sessions
    where "it returns 92 boards" is less convincing than seeing one.
    """
    out = []
    for board in boards:
        rows = []
        for col in board:
            row = ["."] * len(board)
            row[col] = "Q"
            rows.append("".join(row))
        out.append(rows)
    return out


def n_queens_brute(n: int) -> list[tuple[int, ...]]:
    """Reference: try every one of the n^n placements, keep the safe ones.

    Exponential on purpose — it exists so a bitmask bug has something honest
    to be caught against at small n (tests cross-check up to n=7).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    results = []

    def safe(board: list[int]) -> bool:
        r = len(board) - 1
        c = board[-1]
        for other_r, other_c in enumerate(board[:-1]):
            if other_c == c:
                return False
            if abs(other_r - r) == abs(other_c - c):
                return False
        return True

    def place(row: int, board: list[int]):
        if row == n:
            results.append(tuple(board))
            return
        for col in range(n):
            board.append(col)
            if safe(board):
                place(row + 1, board)
            board.pop()

    place(0, [])
    return results