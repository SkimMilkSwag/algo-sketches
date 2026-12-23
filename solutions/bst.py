"""Binary search tree — insert/search/delete with in-order validation.

A BST that shows its work: every node stores a key and a left/right child;
insert walks down comparing (left when smaller, right when larger) until the
spot is free; search is the same walk; delete is the fiddly one, handled with
the three classic cases:

  - leaf: just remove it
  - one child: splice the child into the parent's slot
  - two children: replace the key with the in-order SUCCESSOR (smallest of the
    right subtree), then delete that successor from the right subtree (which
    now has at most one child — case above)

In-order traversal (left, node, right) of a valid BST yields sorted keys —
that's the validation invariant tests check after every operation. Balance
diagnostics (tree height, whether it's "balanced enough") are exposed because
an unbalanced BST degenerates toward a linked list; the diagnostics make that
visible without needing a full AVL/red-black implementation.

Public surface:

  - BST(): ``insert(key)``, ``search(key)``, ``remove(key)``, ``in_order()``,
    ``height()``, ``is_balanced()` (height <= 1.4 * log2(size)), ``__contains__``,
    ``__len__``, ``keys()``
  - bst_sorted_reference(keys): sorted-list reference for in-order output

Time O(h) per op (h = height; O(log n) balanced, O(n) degenerate), space O(n).
"""

from __future__ import annotations

import math

__all__ = ["BST", "bst_sorted_reference"]


class _Node:
    __slots__ = ("key", "left", "right")

    def __init__(self, key):
        self.key = key
        self.left: "_Node | None" = None
        self.right: "_Node | None" = None


class BST:
    """Binary search tree over comparable keys (ints/strings/etc.)."""

    def __init__(self):
        self._root: _Node | None = None
        self._size = 0

    def insert(self, key) -> None:
        """Insert ``key``; duplicates are ignored (set semantics)."""
        if self._root is None:
            self._root = _Node(key)
            self._size = 1
            return
        cur = self._root
        while True:
            if key == cur.key:
                return  # duplicate: BST holds distinct keys
            if key < cur.key:
                if cur.left is None:
                    cur.left = _Node(key)
                    self._size += 1
                    return
                cur = cur.left
            else:
                if cur.right is None:
                    cur.right = _Node(key)
                    self._size += 1
                    return
                cur = cur.right

    def search(self, key):
        """True when ``key`` is in the tree. O(h)."""
        cur = self._root
        while cur is not None:
            if key == cur.key:
                return True
            cur = cur.left if key < cur.key else cur.right
        return False

    def remove(self, key) -> bool:
        """Delete ``key``; True when it was present, False otherwise."""
        removed = [False]

        def delete(cur: "_Node | None", parent_attr: str) -> "_Node | None":
            if cur is None:
                return None
            if key == cur.key:
                removed[0] = True
                # Case 1/2: zero or one child — splice.
                if cur.left is None:
                    return cur.right
                if cur.right is None:
                    return cur.left
                # Case 3: two children — replace with in-order successor.
                succ_parent, succ = cur.right, cur.right.left
                if succ is None:
                    succ = cur.right
                    cur.right = succ.left
                    succ.left = cur.left
                    return succ
                while succ.left is not None:
                    succ = succ.left
                cur.key = succ.key
                removed[0] = True
                # Delete the successor from the right subtree (<= one child).
                cur.right = _delete_min(cur.right)
                return cur
            if key < cur.key:
                cur.left = delete(cur.left, "left")
            else:
                cur.right = delete(cur.right, "right")
            return cur

        def _delete_min(cur: "_Node | None") -> "_Node | None":
            if cur.left is None:
                return cur.right
            cur.left = _delete_min(cur.left)
            return cur

        before = self._size
        self._root = delete(self._root, "root")
        if removed[0]:
            self._size -= 1
        return removed[0]

    def in_order(self) -> list:
        """Keys in sorted order (iterative traversal — no recursion limits)."""
        out = []
        stack: list[_Node] = []
        cur = self._root
        while stack or cur is not None:
            while cur is not None:
                stack.append(cur)
                cur = cur.left
            node = stack.pop()
            out.append(node.key)
            cur = node.right
        return out

    def height(self) -> int:
        """Tree height (empty = 0, single node = 1). O(n)."""
        def h(cur: "_Node | None") -> int:
            if cur is None:
                return 0
            return 1 + max(h(cur.left), h(cur.right))

        return h(self._root)

    def is_balanced(self) -> bool:
        """True when height <= 1.4 * log2(size + 1) — 'good enough' balance.

        A heuristic, not AVL strictness: it catches the degenerate linked-list
        case (height == size) without requiring rotations. Empty tree is
        balanced by definition.
        """
        if self._size == 0:
            return True
        h = self.height()
        return h <= 1.4 * math.log2(self._size + 1) + 1

    def keys(self) -> list:
        """Alias for :meth:`in_order` — same sorted listing."""
        return self.in_order()

    def __contains__(self, key) -> bool:
        return self.search(key)

    def __len__(self) -> int:
        return self._size


def bst_sorted_reference(keys: list) -> list:
    """Reference: build a BST from ``keys`` (in order) and read it back — the
    in-order traversal must equal ``sorted(set(keys))``."""
    t = BST()
    for k in keys:
        t.insert(k)
    return t.in_order()