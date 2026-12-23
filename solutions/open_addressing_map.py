"""Hash table open addressing — linear probing with tombstones and resize.

The repo already has ``chained_hash_map.py`` (separate chaining). This module
adds the OTHER family: open addressing, where every entry lives IN the table
array and collisions are resolved by probing for the next free slot.

  - ``LinearProbingMap()``: put/get/remove with LINEAR probing (step +1 through
    the table, wrapping). Removal uses TOMBSTONES (a deleted marker) — without
    them, a delete in the middle of a probe chain would orphan everything
    after it. Load factor 0.75 triggers resize (rehash into a bigger table);
    tombstones are cleared on resize so they don't accumulate.

  - ``collision_diagnostics()``: per-slot report — occupied / tombstone / empty,
    plus the probe-chain length distribution. The teaching view: you SEE the
    primary clustering linear probing suffers from.

  - ``put_many(items)``: batch insert with diagnostics snapshots before/after,
    for tests that watch clustering grow with load.

Why a separate module from chained_hash_map: the two families fail differently.
Chaining degrades gracefully (lists grow); open addressing clusters (probe
chains lengthen near full). Pinning both side by side is the point.

Public surface: LinearProbingMap, Tombstone sentinel, ProbeStats.

Time O(1) amortized per op (worst case O(n) on a full table with clustering).
Space O(capacity).
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["LinearProbingMap", "Tombstone", "ProbeStats"]


class _Tombstone:
    """Deleted-slot marker. Distinct from None (empty) and from any user value."""

    _instance: "_Tombstone | None" = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "<tombstone>"


Tombstone = _Tombstone()


@dataclass
class ProbeStats:
    """Diagnostics snapshot: slot states and probe-chain lengths."""

    occupied: int = 0
    tombstones: int = 0
    empty: int = 0
    max_chain: int = 0
    chain_lengths: dict[int, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "occupied": self.occupied,
            "tombstones": self.tombstones,
            "empty": self.empty,
            "max_chain": self.max_chain,
        }


class LinearProbingMap:
    """Open-addressing hash map with linear probing and tombstone deletes."""

    _LOAD_LIMIT = 0.75
    _MIN_CAPACITY = 8

    def __init__(self):
        self._cap = self._MIN_CAPACITY
        self._keys: list[object] = [None] * self._cap    # None = empty slot
        self._vals: list[object] = [None] * self._cap
        self._count = 0          # live entries (excludes tombstones)
        self._used = 0           # live + tombstones (drives resize)

    def put(self, key: object, value: object) -> None:
        """Insert or update. O(1) amortized; resizes at load factor 0.75."""
        idx = self._find_slot(key)
        if idx is not None:
            k = self._keys[idx]
            if k is not None and k is not Tombstone:
                self._vals[idx] = value          # update in place
                return
        slot = idx if idx is not None else self._first_free_from(key)
        was_tombstone = self._keys[slot] is Tombstone
        self._keys[slot] = key
        self._vals[slot] = value
        self._count += 1
        if not was_tombstone:
            self._used += 1                      # tombstone reuse doesn't grow _used
        if self._used > self._LOAD_LIMIT * self._cap:
            self._resize()

    def get(self, key: object, default: object = None) -> object:
        """Value for ``key``, or ``default``. O(chain length)."""
        idx = self._find_slot(key)
        if idx is None:
            return default
        k = self._keys[idx]
        if k is None or k is Tombstone:
            return default
        return self._vals[idx]

    def remove(self, key: object) -> bool:
        """Delete ``key`` (leaves a tombstone). True when removed. O(chain)."""
        idx = self._find_slot(key)
        if idx is None:
            return False
        k = self._keys[idx]
        if k is None or k is Tombstone:
            return False
        self._keys[idx] = Tombstone
        self._vals[idx] = None
        self._count -= 1
        self._used += 0          # tombstone still occupies the slot
        return True

    def __contains__(self, key: object) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def __len__(self) -> int:
        return self._count

    def keys(self) -> list[object]:
        return [k for k in self._keys if k is not None and k is not Tombstone]

    def put_many(self, items: list[tuple[object, object]]) -> None:
        """Batch insert — used by tests watching clustering grow."""
        for k, v in items:
            self.put(k, v)

    def collision_diagnostics(self) -> ProbeStats:
        """Slot-state counts and probe-chain lengths. O(n)."""
        stats = ProbeStats()
        chain = 0
        max_chain = 0
        lengths: dict[int, int] = {}
        for i, k in enumerate(self._keys):
            if k is Tombstone:
                stats.tombstones += 1
                chain += 1
            elif k is None:
                stats.empty += 1
                if chain:
                    lengths[chain] = lengths.get(chain, 0) + 1
                    max_chain = max(max_chain, chain)
                chain = 0
            else:
                stats.occupied += 1
                chain += 1
        if chain:
            lengths[chain] = lengths.get(chain, 0) + 1
            max_chain = max(max_chain, chain)
        stats.max_chain = max_chain
        stats.chain_lengths = lengths
        return stats

    # -- internals ------------------------------------------------------------------------------

    def _hash(self, key: object) -> int:
        return hash(key) % self._cap

    def _find_slot(self, key: object) -> int | None:
        """Probe from key's home slot: returns the slot holding key, a tombstone
        after it (reuse candidate), or the first empty slot. None if full loop."""
        start = self._hash(key)
        for i in range(self._cap):
            idx = (start + i) % self._cap
            k = self._keys[idx]
            if k is None:
                return None            # empty — key absent, but slot found below
            if k is Tombstone:
                continue               # skip over deletes
            if k == key:
                return idx
        return None

    def _first_free_from(self, key: object) -> int:
        """First slot for ``key``: home slot, or first tombstone/empty in the chain."""
        start = self._hash(key)
        for i in range(self._cap):
            idx = (start + i) % self._cap
            k = self._keys[idx]
            if k is None or k is Tombstone:
                return idx
        raise RuntimeError("table full — resize should have prevented this")

    def _resize(self) -> None:
        """Rehash into a table at least 2x bigger, clearing tombstones.

        Rebuilds the slot arrays DIRECTLY (not via put) so _count isn't
        double-incremented for every surviving entry.
        """
        new_cap = max(self._cap * 2, self._MIN_CAPACITY)
        old_keys, old_vals = self._keys, self._vals
        self._cap = new_cap
        self._keys = [None] * new_cap
        self._vals = [None] * new_cap
        self._used = 0
        for k, v in zip(old_keys, old_vals):
            if k is not None and k is not Tombstone:
                # Direct insert at the key's home slot chain (no _count change).
                start = hash(k) % new_cap
                idx = start
                while self._keys[idx] is not None:
                    idx = (idx + 1) % new_cap
                self._keys[idx] = k
                self._vals[idx] = v
                self._used += 1


_MISSING = object()   # sentinel distinguishing "absent" from a stored None value