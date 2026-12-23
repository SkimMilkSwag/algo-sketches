"""Trie wildcard matching — '?' single-char and '*' greedy-star over a trie.

The repo already has ``trie.py`` (insert/search/prefix). This module adds the
matching problem that makes tries shine: does a PATTERN with wildcards match a
word, answered by walking the trie with backtracking on '*'.

  - ``WildcardTrie``: insert words; ``matches(pattern)`` returns True when ANY
    inserted word matches. '?' consumes exactly one character; '*' consumes
    zero or more. The walk is DFS over trie edges with memoised (node, pattern-
    position) states so a pathological pattern can't blow up exponentially on
    repeated subproblems.

  - ``wildcard_match(pattern, word)``: standalone matcher (no trie) — the
    classic two-pointer backtracking algorithm. O(n*m) worst case, O(n+m)
    typical. This is the reference the trie cross-checks against.

  - ``trie_matches_all(trie, pattern)``: every inserted word matching the
    pattern — the multi-answer form of matches().

Why a separate module: prefix search (trie.py) stops at the first divergence;
wildcard matching must BACKTRACK on '*' — the difference is the lesson. The
memoised state set (node, pos) is what keeps the backtracking linear-ish on
adversarial patterns like "****a****b****".

Public surface: WildcardTrie, wildcard_match, trie_matches_all, WildcardError.

Time O(words * pattern_len * word_len) worst case for matches(); memoised.
"""

from __future__ import annotations

__all__ = ["WildcardTrie", "wildcard_match", "trie_matches_all", "WildcardError"]


class WildcardError(ValueError):
    """Empty pattern or empty trie query — nothing sensible to match."""


class WildcardTrie:
    """Trie of words with wildcard-pattern matching ('?' = one char, '*' = any run)."""

    def __init__(self):
        # Nested dicts; terminal marker under "" key (same convention as trie.py).
        self._children: dict[str, dict] = {}

    def insert(self, word: str) -> None:
        """Add ``word``. Idempotent — re-inserting is a no-op."""
        node = self._children
        for ch in word:
            node = node.setdefault(ch, {})
        node[""] = True

    def matches(self, pattern: str) -> bool:
        """True when ANY inserted word matches ``pattern``. DFS + memoised states."""
        if not pattern:
            # Empty pattern matches only the empty word (inserted as node[""]).
            return bool(self._children.get("", False))
        # States: (node-id, pattern-position). Node ids via id() of the dict —
        # stable for the trie's lifetime.
        visited: set[tuple[int, int]] = set()

        def dfs(node: dict, pos: int) -> bool:
            key = (id(node), pos)
            if key in visited:
                return False
            visited.add(key)
            if pos == len(pattern):
                return node.get("", False)
            ch = pattern[pos]
            if ch == "*":
                # Star: consume zero or more characters — try every continuation.
                for _ in range(len(node)):
                    pass  # (length doesn't bound it; the recursion does)
                # Zero chars: stay at this node, skip the star.
                if dfs(node, pos + 1):
                    return True
                # One or more chars: follow each child edge, star still active.
                for ch_key, child in node.items():
                    if ch_key == "":
                        continue
                    if dfs(child, pos):        # star stays — consumes more
                        return True
                return False
            # Literal or '?': must consume exactly one character.
            child = node.get(ch) if ch != "?" else None
            if ch == "?":
                # Any single character edge works.
                for ch_key, child_node in node.items():
                    if ch_key != "" and dfs(child_node, pos + 1):
                        return True
                return False
            if child is not None and dfs(child, pos + 1):
                return True
            return False

        return dfs(self._children, 0)

    def matches_all(self, pattern: str) -> list[str]:
        """Every inserted word matching ``pattern``, sorted. DFS collecting terminals."""
        if not pattern:
            return [""] if self._children.get("", False) else []
        out: list[str] = []
        prefix: list[str] = []

        def dfs(node: dict, pos: int) -> None:
            if pos == len(pattern):
                if node.get("", False):
                    out.append("".join(prefix))
                return
            ch = pattern[pos]
            if ch == "*":
                if dfs(node, pos + 1):               # star consumes zero
                    pass
                for ch_key, child in node.items():
                    if ch_key == "":
                        continue
                    prefix.append(ch_key)
                    dfs(child, pos)                  # star stays active
                    prefix.pop()
                return
            if ch == "?":
                for ch_key, child_node in node.items():
                    if ch_key != "":
                        prefix.append(ch_key)
                        dfs(child_node, pos + 1)
                        prefix.pop()
                return
            child = node.get(ch)
            if child is not None:
                prefix.append(ch)
                dfs(child, pos + 1)
                prefix.pop()

        dfs(self._children, 0)
        out.sort()
        return out


def wildcard_match(pattern: str, word: str) -> bool:
    """Standalone wildcard matcher: '?' = one char, '*' = any run. Two-pointer backtracking.

    The reference implementation the trie cross-checks against. ``star_p`` /
    ``star_w`` remember the last '*' seen so backtracking resumes exactly there.
    """
    p = w = 0
    star_p = -1
    star_w = 0
    while w < len(word):
        if p < len(pattern) and (pattern[p] == "?" or pattern[p] == word[w]):
            p += 1
            w += 1
        elif p < len(pattern) and pattern[p] == "*":
            star_p = p
            p += 1
            star_w = w
        elif star_p >= 0:
            # Backtrack: the '*' consumes one more character.
            p = star_p + 1
            star_w += 1
            w = star_w
        else:
            return False
    # Trailing '*'s can match the empty remainder; trailing literals cannot.
    while p < len(pattern) and pattern[p] == "*":
        p += 1
    return p == len(pattern)


def trie_matches_all(trie: WildcardTrie, pattern: str) -> list[str]:
    """Convenience: every matching word (sorted)."""
    return trie.matches_all(pattern)