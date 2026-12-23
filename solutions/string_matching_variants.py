"""String matching variants — prefix function (KMP) and Z-array, cross-checked.

The repo already has ``kmp.py`` (failure-function search). This module adds the
two companion structures side by side, because they answer overlapping questions
with different machinery:

  - ``prefix_function(s)``: for each position i, the length of the longest
    proper prefix of s that equals s[:i+1]'s suffix... precisely: pi[i] = length
    of the longest border (proper prefix == suffix) of s[:i+1]. This IS the KMP
    failure function — re-derived here so the Z-array cross-check has a partner.

  - ``z_array(s)``: z[i] = length of the longest common prefix of s and s[i:].
    z[0] is conventionally len(s) (or 0 — pinned here as len(s), the more common
    convention). The Z-array solves "pattern in text" in O(n+m) by concatenating
    pattern + '#' + text and reading z-values >= m.

  - ``search_z(pattern, text)``: occurrence start indices via the Z-array.
  - ``search_kmp(pattern, text)``: occurrence start indices via the prefix
    function (the repo's kmp.py style, reimplemented for self-containment).

The cross-check: on random strings, search_z and search_kmp must return
identical index lists, and both must match str.find's occurrences. That triple
agreement is what catches off-by-one bugs in either structure.

Public surface: prefix_function, z_array, search_z, search_kmp, borders_of.

Time O(n) per structure; O(n+m) per search. Space O(n).
"""

from __future__ import annotations

__all__ = ["prefix_function", "z_array", "search_z", "search_kmp", "borders_of"]


def prefix_function(s: str) -> list[int]:
    """KMP failure function: pi[i] = longest proper border length of s[:i+1]. O(n).

    ``borders_of("abab")`` == [0, 0, 1, 2] — "abab"'s prefixes that are also
    suffixes at each position. pi[0] is always 0 (no proper border of a
    single character).
    """
    pi = [0] * len(s)
    k = 0
    for i in range(1, len(s)):
        while k > 0 and s[i] != s[k]:
            k = pi[k - 1]
        if s[i] == s[k]:
            k += 1
        pi[i] = k
    return pi


def z_array(s: str) -> list[int]:
    """Z-array: z[i] = longest common prefix of s and s[i:]. O(n).

    z[0] = len(s) by convention (the whole string matches itself). The classic
    two-window algorithm: reuse previously computed z-boxes to skip work.
    """
    n = len(s)
    if n == 0:
        return []
    z = [0] * n
    z[0] = n
    left = right = 0
    for i in range(1, n):
        if i < right:
            z[i] = min(right - i, z[i - left])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] > right:
            left, right = i, i + z[i]
    return z


def search_kmp(pattern: str, text: str) -> list[int]:
    """All occurrence start indices of ``pattern`` in ``text`` via KMP. O(n+m)."""
    if not pattern:
        return []
    pi = prefix_function(pattern)
    out: list[int] = []
    k = 0
    for i, ch in enumerate(text):
        while k > 0 and ch != pattern[k]:
            k = pi[k - 1]
        if ch == pattern[k]:
            k += 1
        if k == len(pattern):
            out.append(i - k + 1)
            k = pi[k - 1]
    return out


def search_z(pattern: str, text: str) -> list[int]:
    """All occurrence start indices via the Z-array on pattern#text. O(n+m)."""
    if not pattern:
        return []
    combo = pattern + "#" + text
    z = z_array(combo)
    m = len(pattern)
    out: list[int] = []
    for i in range(m + 1, len(combo)):
        if z[i] == m:
            out.append(i - m - 1)
    return out


def borders_of(s: str) -> list[int]:
    """All border lengths of s (longest first): the chain pi[n-1], pi[pi[n-1]-1], ...

    Useful for periodicity questions ("is s made of repeated copies of its
    prefix?") — s has period p iff p >= len(s) - pi[-1].
    """
    if not s:
        return []
    pi = prefix_function(s)
    chain: list[int] = []
    k = pi[-1] if pi else 0
    while k > 0:
        chain.append(k)
        k = pi[k - 1]
    return chain