"""Hash map with separate chaining — put/get/remove, load-factor resize, collisions.

A hash map that shows its workings: keys are hashed into buckets, each bucket
is a linked list (the "chain") of entries with equal hashes, and when the
load factor (entries / buckets) crosses a threshold the table RESIZES — all
entries are rehashed into a larger bucket array. That's the whole structure,
and this module implements it with diagnostics exposed:

  - ``put(key, value)``: insert or update; triggers resize when the load
    factor exceeds ``max_load`` (default 0.75)
  - ``get(key)`` / ``__getitem__``: lookup; KeyError when absent
  - ``remove(key)``: delete from the chain; KeyError when absent
  - ``collisions()``: per-bucket chain lengths — the diagnostic that makes
    hashing visible (a good hash keeps chains at length ~1; a bad one stacks
    everything in bucket 0)
  - ``bucket_of(key)``: which bucket a key lands in, for teaching moments

The hash function is ``hash(key) % capacity`` with capacity always a power of
two (so the modulo is a mask — the classic speed trick). Resize doubles the
capacity and rehashes every entry; tests pin that lookups survive resizes and
that collision counts behave sanely on adversarial key sets.

Public surface:

  - ChainedHashMap(capacity=8, max_load=0.75): the map itself, plus ``len()``,
    ``__contains__``, ``keys()``, ``items()``, ``stats()`` (entries, buckets,
    load factor, longest chain)
  - chained_reference(pairs): dict-based reference for tests

Time O(1) average per op, O(n) worst (all keys collide). Space O(n).
"""

from __future__ import annotations

__all__ = ["ChainedHashMap"]


class ChainedHashMap:
    """Separate-chaining hash map with power-of-two capacity and load resize."""

    def __init__(self, capacity: int = 8, max_load: float = 0.75):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        # Round up to a power of two so bucket = hash & (capacity - 1).
        cap = 1
        while cap < capacity:
            cap <<= 1
        self._capacity = cap
        self._max_load = max_load
        self._buckets: list[list[tuple]] = [[] for _ in range(cap)]
        self._size = 0

    def _index(self, key) -> int:
        return hash(key) & (self._capacity - 1)

    def put(self, key, value) -> None:
        """Insert or update ``key``; resize when the load factor exceeds max_load."""
        idx = self._index(key)
        chain = self._buckets[idx]
        for i, (k, _) in enumerate(chain):
            if k == key:
                chain[i] = (key, value)  # update in place
                return
        chain.append((key, value))
        self._size += 1
        if self._size > self._max_load * self._capacity:
            self._resize()

    def get(self, key, default=None):
        """Value for ``key``, or ``default`` when absent."""
        idx = self._index(key)
        for k, v in self._buckets[idx]:
            if k == key:
                return v
        return default

    def remove(self, key):
        """Delete ``key``; returns its value. KeyError when absent."""
        idx = self._index(key)
        chain = self._buckets[idx]
        for i, (k, v) in enumerate(chain):
            if k == key:
                del chain[i]
                self._size -= 1
                return v
        raise KeyError(key)

    def _resize(self) -> None:
        """Double the capacity and rehash every entry."""
        old = self._buckets
        self._capacity <<= 1
        self._buckets = [[] for _ in range(self._capacity)]
        for chain in old:
            for entry in chain:
                self._buckets[self._index(entry[0])].append(entry)

    def __getitem__(self, key):
        idx = self._index(key)
        for k, v in self._buckets[idx]:
            if k == key:
                return v
        raise KeyError(key)

    def __contains__(self, key) -> bool:
        idx = self._index(key)
        return any(k == key for k, _ in self._buckets[idx])

    def __len__(self) -> int:
        return self._size

    def keys(self):
        """All keys (chain order within buckets — not sorted)."""
        return [k for chain in self._buckets for k, _ in chain]

    def items(self):
        """All (key, value) pairs."""
        return [(k, v) for chain in self._buckets for k, v in chain]

    def collisions(self) -> list[int]:
        """Chain length per bucket — the hashing diagnostic.

        A well-distributed key set keeps every chain at length 0 or 1; this
        list makes bad hashes (and adversarial inputs) visible at a glance.
        """
        return [len(chain) for chain in self._buckets]

    def bucket_of(self, key) -> int:
        """Which bucket ``key`` lands in (for teaching moments)."""
        return self._index(key)

    def stats(self) -> dict:
        """``{entries, buckets, load_factor, longest_chain}`` snapshot."""
        chains = self.collisions()
        return {
            "entries": self._size,
            "buckets": self._capacity,
            "load_factor": self._size / self._capacity if self._capacity else 0.0,
            "longest_chain": max(chains) if chains else 0,
        }


def chained_reference(pairs: list[tuple]) -> dict:
    """Plain-dict reference for tests: same put/get/remove semantics."""
    d: dict = {}
    for k, v in pairs:
        d[k] = v
    return d