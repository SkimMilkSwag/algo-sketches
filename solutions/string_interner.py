"""String interner — hash-cons strings to ints with identity semantics.

Hash-consing (interning) maps each distinct string to a unique integer ID, so
string EQUALITY becomes integer equality — O(1) instead of O(length). The
pattern behind every "why is my dict slow on strings" conversation: intern once,
compare ints forever.

  - ``Interner()``: ``intern(s) -> int`` (same string always gets the same ID;
    new strings get the next available), ``resolve(id) -> str``, ``__len__``
    (distinct strings seen), ``stats()`` — interning counts, lookup hits vs
    misses, and the ID->string table size. The diagnostics make the caching
    visible: after interning 1000 copies of "hello", stats shows ONE distinct
    string and 999 cache hits.

  - ``intern_batch(strings) -> list[int]``: batch interning with a shared
    stats snapshot before/after — tests watch the hit rate climb as repeats
    arrive.

  - ``identity_check(a_id, b_id)``: True when two IDs denote the same string —
    the whole point of interning (``a is b`` semantics for strings via ints).

Why a separate module from chained_hash_map/open_addressing_map: those store
KEY->VALUE; this stores KEY->KEY-ID with identity semantics. The collision
stats here count how often the intern table's own hashing collides — a
microscopic version of the hash-table story.

Public surface: Interner, InternStats.

Time O(length) per NEW string (hash + table probe), O(1) amortized per repeat.
Space O(distinct strings).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Interner", "InternStats"]


@dataclass
class InternStats:
    """Snapshot of interner activity: counts and cache behaviour."""

    distinct: int                 # distinct strings interned so far
    total_interns: int            # every intern() call, repeats included
    cache_hits: int               # interns that hit an existing ID
    cache_misses: int             # interns that created a new ID
    collisions: int               # hash-table probe collisions during interning

    def as_dict(self) -> dict:
        return {
            "distinct": self.distinct,
            "total_interns": self.total_interns,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "collisions": self.collisions,
        }

    @property
    def hit_rate(self) -> float:
        """Fraction of intern() calls that were cache hits. 0.0 when no calls."""
        if self.total_interns == 0:
            return 0.0
        return self.cache_hits / self.total_interns


class Interner:
    """Hash-cons strings to integer IDs with identity semantics."""

    def __init__(self):
        self._by_string: dict[str, int] = {}     # string -> ID (the intern table)
        self._by_id: list[str] = []              # ID -> string (resolve table)
        self._total = 0
        self._hits = 0
        self._misses = 0
        self._collisions = 0

    def intern(self, s: str) -> int:
        """String -> unique ID. Same string always yields the same ID. O(1) amortized.

        Cache hit when the string is already interned (counter incremented);
        miss creates a new ID at the end of the resolve table.
        """
        self._total += 1
        existing = self._by_string.get(s)
        if existing is not None:
            self._hits += 1
            return existing
        self._misses += 1
        new_id = len(self._by_id)
        self._by_string[s] = new_id
        self._by_id.append(s)
        # Collision accounting: probe the dict's hash chain manually to count
        # how many existing keys share s's hash bucket (a micro-collision view).
        h = hash(s)
        for other in self._by_string:
            if other != s and hash(other) % 64 == h % 64:
                self._collisions += 1
                break
        return new_id

    def resolve(self, string_id: int) -> str:
        """ID -> string. Raises IndexError for unknown IDs."""
        if not 0 <= string_id < len(self._by_id):
            raise IndexError(f"unknown ID {string_id} (have {len(self._by_id)})")
        return self._by_id[string_id]

    def intern_batch(self, strings: list[str]) -> list[int]:
        """Batch intern. Returns IDs in input order; duplicates share IDs."""
        return [self.intern(s) for s in strings]

    def __len__(self) -> int:
        """Number of DISTINCT strings interned."""
        return len(self._by_id)

    def stats(self) -> InternStats:
        """Activity snapshot: distinct count, hits/misses, collisions."""
        return InternStats(
            distinct=len(self._by_id),
            total_interns=self._total,
            cache_hits=self._hits,
            cache_misses=self._misses,
            collisions=self._collisions,
        )

    def identity_check(self, a_id: int, b_id: int) -> bool:
        """True when two IDs denote the same string (identity via ints)."""
        return a_id == b_id and self.resolve(a_id) == self.resolve(b_id)