"""Trie (prefix tree) — insert, exact search, prefix search, prefix counts.

A trie stores strings by sharing their prefixes: each node holds a dict of
character -> child node plus an ``end_of_word`` flag. Inserting "car" and
"cart" shares the c-a-r path, so memory scales with the total *distinct
prefix* length, not the sum of word lengths. Lookups are O(len(word)) — no
hashing, no comparisons against other words.

The four operations here are the ones that make a trie worth having:

  - ``insert(word)``: walk/create one node per character, flag the last
  - ``search(word)``: walk; True only when the final node is flagged (a prefix
    that was never *completed* as a word is not a match)
  - ``starts_with(prefix)``: walk; True when every node exists (prefixes count
    even without a completed word at the end)
  - ``count_prefixes(prefix)``: how many inserted words start with prefix —
    the substring-count trick that plain dicts cannot do

Public surface:

  - Trie(): the tree itself, with the four methods above plus ``words()``
  - trie_words_reference(words): dict-based reference for tests (set of words,
    prefix counts via startswith)

Time O(L) per operation (L = word length), space O(total prefix characters).
"""

from __future__ import annotations

__all__ = ["Trie", "trie_words_reference"]


class Trie:
    """Prefix tree over string keys.

    Empty-string handling: ``insert("")`` flags the root, so ``search("")``
    is True and ``count_prefixes("")`` counts every word — consistent with
    "the empty string is a prefix of everything".
    """

    def __init__(self) -> None:
        self._children: dict[str, Trie] = {}
        self._end = False
        self._count = 0  # words passing through this node (prefix counts)

    def insert(self, word: str) -> None:
        """Add ``word``; re-inserting the same word is a no-op (count stable)."""
        node = self
        for ch in word:
            child = node._children.get(ch)
            if child is None:
                child = Trie()
                node._children[ch] = child
            node = child
        if not node._end:
            node._end = True
            # Only a FIRST insert bumps the pass-through counts (so repeats
            # don't inflate prefix counts); walk the path again to do it.
            node = self
            for ch in word:
                node = node._children[ch]
                node._count += 1

    def search(self, word: str) -> bool:
        """True when ``word`` was inserted as a complete word."""
        node = self._find(word)
        return node is not None and node._end

    def starts_with(self, prefix: str) -> bool:
        """True when some inserted word begins with ``prefix``."""
        return self._find(prefix) is not None

    def count_prefixes(self, prefix: str) -> int:
        """Number of inserted words that start with ``prefix``.

        0 when the prefix was never seen; otherwise the pass-through count
        recorded at the prefix's final node during inserts. The empty prefix
        matches every word — its "final node" is the root, whose count is
        bumped on every first insert.
        """
        if prefix == "":
            return self._root_count()
        node = self._find(prefix)
        return node._count if node is not None else 0

    def _root_count(self) -> int:
        # Count of words inserted (first time each): sum of end flags is the
        # cleanest definition and matches startswith("") == every word.
        return sum(1 for _ in self.words())

    def words(self) -> list[str]:
        """Every inserted word, in lexicographic order (DFS with sorted keys)."""
        out: list[str] = []

        def walk(node: Trie, path: str):
            if node._end:
                out.append(path)
            for ch in sorted(node._children):
                walk(node._children[ch], path + ch)

        walk(self, "")
        return out

    def _find(self, s: str) -> "Trie | None":
        node = self
        for ch in s:
            nxt = node._children.get(ch)
            if nxt is None:
                return None
            node = nxt
        return node

    def __contains__(self, word: str) -> bool:
        return self.search(word)

    def __len__(self) -> int:
        # Number of distinct inserted words (end flags), not node count.
        return sum(1 for _ in self.words())


def trie_words_reference(words: list[str]) -> dict:
    """Dict-based reference: ``{"words": set, "prefix_counts": fn}``.

    Tests cross-check the trie against this on random word lists — the
    reference is deliberately boring (a set plus startswith scans) so a trie
    bug has nothing clever to hide behind.
    """
    word_set = set(words)

    def prefix_count(prefix: str) -> int:
        return sum(1 for w in word_set if w.startswith(prefix))

    return {"words": word_set, "prefix_count": prefix_count}