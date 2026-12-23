"""KMP string matching — failure-function construction and linear-time search.

Knuth-Morris-Pratt finds every occurrence of ``pattern`` in ``text`` in
O(n + m) time: build the *failure function* (a.k.a. longest-proper-prefix-that
-is-also-suffix table, often called the "prefix table" or LPS array) for the
pattern, then scan the text once, using that table to decide how far to shift
the pattern on a mismatch instead of restarting from scratch.

The failure function is the whole algorithm: ``lps[i]`` = length of the longest
proper prefix of ``pattern`` that is also a suffix of ``pattern[:i+1]``. On a
mismatch at text position j with pattern position k, KMP falls back to
``lps[k-1]`` (recursively) — the previously matched prefix tells us exactly
where the next candidate alignment starts, so no text character is ever
re-examined. That's the difference from the naive O(n*m) scan.

Public surface:

  - failure_function(pattern): the LPS array (empty pattern -> empty list)
  - kmp_search(text, pattern): list of starting indices of every match
  - kmp_search_first(text, pattern): first match index or -1
  - kmp_count(text, pattern): number of occurrences (overlapping counted)

Time O(n + m), space O(m). Overlapping matches are included ("aa" in "aaa"
matches at 0 and 1) — the fallback walk is what makes overlap work.
"""

from __future__ import annotations

__all__ = ["failure_function", "kmp_search", "kmp_search_first", "kmp_count"]


def failure_function(pattern: str) -> list[int]:
    """LPS table: ``lps[i]`` = longest proper prefix of ``pattern[:i+1]``
    that is also a suffix of it.

    Built in one pass with the classic two-pointer trick: ``length`` tracks
    the current candidate prefix length; on a mismatch it falls back through
    ``lps[length - 1]`` until a match or zero. The empty pattern yields [].
    """
    lps = [0] * len(pattern)
    length = 0
    for i in range(1, len(pattern)):
        while length > 0 and pattern[i] != pattern[length]:
            length = lps[length - 1]
        if pattern[i] == pattern[length]:
            length += 1
        lps[i] = length
    return lps


def kmp_search(text: str, pattern: str) -> list[int]:
    """Every starting index in ``text`` where ``pattern`` occurs.

    Overlapping matches are included. An empty pattern matches at every
    position 0..len(text) (the standard convention); a pattern longer than the
    text yields [].
    """
    if not pattern:
        return list(range(len(text) + 1))
    lps = failure_function(pattern)
    matches = []
    j = 0  # characters of pattern matched so far
    for i, ch in enumerate(text):
        while j > 0 and ch != pattern[j]:
            j = lps[j - 1]
        if ch == pattern[j]:
            j += 1
        if j == len(pattern):
            matches.append(i - j + 1)
            j = lps[j - 1]  # allow overlapping next match
    return matches


def kmp_search_first(text: str, pattern: str) -> int:
    """Index of the first occurrence, or -1 when there is none."""
    if not pattern:
        return 0
    lps = failure_function(pattern)
    j = 0
    for i, ch in enumerate(text):
        while j > 0 and ch != pattern[j]:
            j = lps[j - 1]
        if ch == pattern[j]:
            j += 1
        if j == len(pattern):
            return i - j + 1
    return -1


def kmp_count(text: str, pattern: str) -> int:
    """Number of occurrences of ``pattern`` in ``text`` (overlaps counted)."""
    return len(kmp_search(text, pattern))