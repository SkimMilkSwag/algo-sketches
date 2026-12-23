"""Longest common subsequence — DP with alignment printing and brute reference.

The repo already has ``longest_common_subsequence.py`` (length-only DP). This
module adds the two things that module deliberately omits:

  - ``lcs_align(a, b)``: the actual ALIGNMENT — the two interleaved strings
    showing which characters are matched and which are skipped (gaps marked
    with '-'). Built by walking the DP table backwards from (m, n): at each
    cell, if a[i-1] == b[j-1] it's a match (take both), otherwise step toward
    the larger table value. The result is the diff-style output people actually
    want from an LCS solver.

  - ``lcs_length(a, b)`` + ``lcs_brute(a, b)``: length via the standard DP and
    via exhaustive subsequence enumeration (2^m subsets of a, checked against
    b) — the honest cross-check for small inputs.

The alignment walk is where off-by-ones hide: the backwards walk must compare
table values BEFORE checking equality (a match at a cell whose table value
came from a different direction would still be a valid LCS, but the canonical
one prefers the DP's own path). Tests pin both the length and the alignment's
consistency (de-gapping each side must reproduce a subsequence of the other).

Public surface:

  - lcs_length(a, b): length of the LCS (0 for empty inputs)
  - lcs_align(a, b): (aligned_a, aligned_b) strings with '-' gaps
  - lcs_brute(a, b): exhaustive-subsequence reference length
  - alignment_is_consistent(a, b, aligned_a, aligned_b): helper for tests

Time O(m*n), space O(m*n) table (alignment needs the full table, not a rolling
row — that's the cost of reconstruction).
"""

from __future__ import annotations

__all__ = ["lcs_length", "lcs_align", "lcs_brute", "alignment_is_consistent"]


def lcs_length(a: str, b: str) -> int:
    """Length of the longest common subsequence. O(m*n) DP, full table.

    ``table[i][j]`` = LCS length of a[:i] and b[:j]. Match cells take
    ``table[i-1][j-1] + 1``; mismatches take the max of skipping either side.
    Empty inputs give 0.
    """
    m, n = len(a), len(b)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    return table[m][n]


def lcs_align(a: str, b: str) -> tuple[str, str]:
    """The alignment: two strings with '-' marking skipped characters.

    Walks the DP table backwards from (m, n). At each cell: equal characters
    are a match (emit both, step diagonally); otherwise step toward whichever
    neighbour holds the larger table value (the DP's own preferred path). The
    emitted strings have the same length and line up character by character —
    de-gapping either side yields a common subsequence of length lcs_length.
    """
    m, n = len(a), len(b)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    out_a: list[str] = []
    out_b: list[str] = []
    i, j = m, n
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1]:
            out_a.append(a[i - 1])
            out_b.append(b[j - 1])
            i -= 1
            j -= 1
        elif table[i - 1][j] >= table[i][j - 1]:
            out_a.append(a[i - 1])
            out_b.append("-")
            i -= 1
        else:
            out_a.append("-")
            out_b.append(b[j - 1])
            j -= 1
    while i > 0:
        out_a.append(a[i - 1])
        out_b.append("-")
        i -= 1
    while j > 0:
        out_a.append("-")
        out_b.append(b[j - 1])
        j -= 1
    return ("".join(reversed(out_a)), "".join(reversed(out_b)))


def lcs_brute(a: str, b: str) -> int:
    """Reference: enumerate every subsequence of ``a``, keep the longest in ``b``. O(2^m * n)."""
    m = len(a)
    best = 0
    for mask in range(1 << m):
        sub = "".join(a[i] for i in range(m) if mask & (1 << i))
        if _is_subsequence(sub, b):
            best = max(best, len(sub))
    return best


def _is_subsequence(sub: str, full: str) -> bool:
    it = iter(full)
    return all(ch in it for ch in sub)


def alignment_is_consistent(a: str, b: str, aligned_a: str, aligned_b: str) -> bool:
    """True when the alignment is valid: same length, de-gapped sides are common subsequences.

    Checks: (1) both aligned strings have equal length; (2) removing '-' from
    aligned_a gives a subsequence of a, and likewise for b; (3) the matched
    positions (where neither side is '-') carry equal characters; (4) the
    number of matched positions equals lcs_length(a, b).
    """
    if len(aligned_a) != len(aligned_b):
        return False
    # De-gapped sides must be subsequences of the originals.
    degap_a = aligned_a.replace("-", "")
    degap_b = aligned_b.replace("-", "")
    if not _is_subsequence(degap_a, a) or not _is_subsequence(degap_b, b):
        return False
    matches = 0
    for ca, cb in zip(aligned_a, aligned_b):
        if ca == "-" and cb == "-":
            return False  # a gap on both sides skips nothing — invalid
        if ca != "-" and cb != "-":
            if ca != cb:
                return False
            matches += 1
    return matches == lcs_length(a, b)