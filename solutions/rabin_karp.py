"""Rabin-Karp rolling hash — substring search with polynomial hashing.

The string-search algorithm that earns its keep on REPEATED windows: compute
the hash of the pattern once, then SLIDE it across the text updating the hash
in O(1) per position (drop the leaving character's contribution, add the
entering one). Candidate matches are confirmed by direct comparison — the
hash is a cheap filter, not the answer.

  - ``RollingHash(base, mod)``: the hash parameters. ``base`` controls the
    polynomial (usually > alphabet size), ``mod`` controls collision rate
    (prime, usually large). ``hash_window(s)`` hashes a string; ``roll(old,
    new_leaving, new_entering)`` slides the window in O(1).

  - ``rabin_karp(pattern, text, base, mod)``: all occurrence start indices.
    O(n + m) expected — hash filter plus confirmation. The false-positive
    story: two different strings CAN share a hash (especially mod-small);
    the confirmation step catches every one, so correctness never depends on
    the hash being perfect.

  - ``false_positive_rate(trials, base, mod, length)``: empirical collision
    rate — how often two random strings of ``length`` collide under these
    parameters. The teaching knob: smaller mod -> more collisions; the test
    pins that a large mod drives the rate toward zero.

  - ``rabin_karp_brute(pattern, text)``: O(n*m) reference for cross-checks.

Why a separate module: the repo's kmp.py and string_matching_variants.py cover
failure-function and Z-array searches. Rabin-Karp is the THIRD family — hash
instead of prefix structure — and its rolling update is the part people
remember wrong (the base^(m-1) coefficient for the leaving character).

Public surface: RollingHash, rabin_karp, rabin_karp_brute, false_positive_rate,
RollingHashError.

Time O(n + m) expected per search. Space O(1).
"""

from __future__ import annotations

import random

__all__ = ["RollingHash", "rabin_karp", "rabin_karp_brute", "false_positive_rate", "RollingHashError"]


class RollingHashError(ValueError):
    """Bad parameters: base <= 1, mod <= 1, or window shorter than pattern."""


class RollingHash:
    """Polynomial rolling hash with O(1) window slides."""

    def __init__(self, base: int = 256, mod: int = 1_000_000_007):
        if base <= 1:
            raise RollingHashError(f"base must be > 1, got {base}")
        if mod <= 1:
            raise RollingHashError(f"mod must be > 1, got {mod}")
        self.base = base
        self.mod = mod

    def hash_window(self, s: str) -> int:
        """Polynomial hash of ``s``: sum(s[i] * base^(len-1-i)) mod mod. O(len)."""
        h = 0
        for ch in s:
            h = (h * self.base + ord(ch)) % self.mod
        return h

    def slide(self, old_hash: int, leaving: str, entering: str, window_len: int) -> int:
        """Roll the window: drop ``leaving``'s contribution, add ``entering``'s. O(1).

        The coefficient for the leaving character is base^(window_len - 1) —
        forgetting it (using base^0 = 1) is THE classic Rabin-Karp bug: the
        hash stops tracking position and every window looks like every other.
        """
        coeff = pow(self.base, window_len - 1, self.mod)
        h = (old_hash - ord(leaving) * coeff) % self.mod
        h = (h * self.base + ord(entering)) % self.mod
        return h % self.mod


def rabin_karp(pattern: str, text: str, base: int = 256, mod: int = 1_000_000_007) -> list[int]:
    """All occurrence start indices of ``pattern`` in ``text``. O(n + m) expected.

    Hash-filter then confirm: a window whose hash matches the pattern's is
    compared character-by-character before counting. False positives (hash
    collision without a real match) are filtered by the confirmation, so the
    answer is exact regardless of mod.
    """
    if not pattern:
        return []
    m, n = len(pattern), len(text)
    if m > n:
        return []
    rh = RollingHash(base, mod)
    pat_hash = rh.hash_window(pattern)
    out: list[int] = []
    win_hash = rh.hash_window(text[:m])
    for start in range(n - m + 1):
        if start > 0:
            win_hash = rh.slide(win_hash, text[start - 1], text[start + m - 1], m)
        if win_hash == pat_hash and text[start : start + m] == pattern:
            out.append(start)
    return out


def rabin_karp_brute(pattern: str, text: str) -> list[int]:
    """Reference: scan every window. O(n * m)."""
    if not pattern:
        return []
    m, n = len(pattern), len(text)
    return [i for i in range(n - m + 1) if text[i : i + m] == pattern]


def false_positive_rate(
    trials: int = 2000, base: int = 256, mod: int = 1_000_000_007, length: int = 8, seed: int | None = None
) -> float:
    """Empirical collision rate: fraction of random string pairs that share a hash.

    The teaching knob made measurable — with mod = 1_000_000_007 and length 8
    over a small alphabet, collisions are rare; with mod = 101 they're common.
    Tests pin both directions.
    """
    rng = random.Random(seed)
    alphabet = "abcdefgh"[: max(2, min(8, length))]
    collisions = 0
    for _ in range(trials):
        a = "".join(rng.choice(alphabet) for _ in range(length))
        b = "".join(rng.choice(alphabet) for _ in range(length))
        if a != b:
            rh = RollingHash(base, mod)
            if rh.hash_window(a) == rh.hash_window(b):
                collisions += 1
    pairs = trials
    return collisions / pairs if pairs else 0.0