"""Trie autocomplete — prefix-ranked suggestions with frequency tie-breaks.

The repo already has ``trie.py`` (insert/search/prefix queries). This module
adds the feature that makes a trie worth having in an app: AUTOCOMPLETE. Given
a corpus of weighted words (frequency counts), ``suggest(prefix, k)`` returns
the k words under that prefix ranked by frequency descending, with ties broken
by lexicographic order — the exact behaviour a search box needs.

The ranking rule matters as much as the traversal: two words with equal
frequency must come out in stable, predictable order (alphabetical), which is
what ``sorted(..., key=(-freq, word))`` gives. The brute reference does the
same ranking over a flat list of (word, freq) pairs — no tree — so any drift
between trie traversal and naive filtering shows up as a mismatch.

Public surface:

  - Autocomplete(corpus): build from [(word, freq)] pairs; ``suggest(prefix, k)``
    returns ranked suggestions; ``word_count(prefix)`` counts indexed words
  - suggest_brute(corpus, prefix, k): flat-list reference ranking

Time O(L + S log S) where L is prefix length and S the number of matches.
Space O(total characters).
"""

from __future__ import annotations

__all__ = ["Autocomplete", "suggest_brute"]


class Autocomplete:
    """Prefix tree over a weighted corpus, with ranked suggestions."""

    def __init__(self, corpus: list[tuple[str, int]]):
        self._children: dict[str, dict] = {}
        self._freq: int | None = None  # set on end-of-word nodes
        for word, freq in corpus:
            self._insert(word, freq)

    def _insert(self, word: str, freq: int) -> None:
        node = self._children
        for ch in word:
            node = node.setdefault(ch, {})
        node[""] = max(node.get("", 0), freq)  # end marker holds the frequency

    def suggest(self, prefix: str, k: int = 10) -> list[str]:
        """Top-k words under ``prefix``: frequency descending, then alphabetical.

        Returns fewer than k when the prefix has fewer matches (including zero).
        Empty prefix suggests from the whole corpus.
        """
        node = self._children
        for ch in prefix:
            if ch not in node:
                return []
            node = node[ch]
        matches: list[tuple[int, str]] = []
        _collect(node, prefix, matches)
        matches.sort(key=lambda t: (-t[0], t[1]))
        return [w for _, w in matches[:k]]

    def word_count(self, prefix: str) -> int:
        """Number of indexed words under ``prefix`` (empty prefix = whole corpus)."""
        node = self._children
        for ch in prefix:
            if ch not in node:
                return 0
            node = node[ch]
        count = 0
        stack = [(node, prefix)]
        while stack:
            n, acc = stack.pop()
            if "" in n:
                count += 1
            for ch, child in n.items():
                if ch != "":
                    stack.append((child, acc + ch))
        return count


def _collect(node: dict, acc: str, out: list[tuple[int, str]]) -> None:
    """DFS the subtree under ``node``, emitting (freq, word) for end markers."""
    if "" in node:
        out.append((node[""], acc))
    for ch, child in node.items():
        if ch != "":
            _collect(child, acc + ch, out)


def suggest_brute(corpus: list[tuple[str, int]], prefix: str, k: int = 10) -> list[str]:
    """Reference: filter the flat corpus by prefix, rank the same way. O(n log n)."""
    matches = [(f, w) for w, f in corpus if w.startswith(prefix)]
    matches.sort(key=lambda t: (-t[0], t[1]))
    return [w for _, w in matches[:k]]