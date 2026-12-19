"""Huffman coding — greedy frequency merge (optimal prefix-free codes).

Given a symbol -> weight table (weights are relative frequencies, any
positive numbers work), build the optimal prefix code: repeatedly merge the
two least-weight nodes into their sum until one tree remains.  The two
children of each merged node get bit 0 (first) and 1 (second), so the
tree's root-to-leaf paths are the codewords.

Optimality sketch (why the greedy merge is safe): total cost is
sum weight * depth, and the two shallowest symbols in any optimal code sit
at the deepest level as siblings — otherwise swapping them into sibling
slots cannot raise the cost.  Merging them into one node of combined weight
reproduces exactly that sibling pair's contribution (parent weight = child
sum, depths shift by one), so an optimal code for the merged table lifts to
one for the original.  The same argument applies after every merge.

  - huffman_lengths(weights): codeword length per symbol
  - huffman_decode(bits, lengths): canonical decode from lengths alone
  - huffman_brute_lengths(weights): exhaustive tree reference

``huffman_lengths`` builds the merge tree with a min-heap (ties broken on
symbol for leaves, insertion order for internal nodes) and then walks it to
read off each leaf's depth.  ``huffman_decode`` derives the canonical code
from the lengths alone — sort by (length, symbol), assign consecutive codes
within each length bucket — and walks the bit string through a
depth-indexed lookup table.  Both functions are deterministic.

Time O(V log V) for the merge (V = number of symbols), decoding O(bits).
Space O(V) for the tree.
"""

__all__ = [
    "huffman_lengths",
    "huffman_decode",
    "huffman_brute_lengths",
]


class _Node:
    """Internal tree node: a leaf (sym set) or an internal merge (left/right)."""

    __slots__ = ("weight", "sym", "left", "right", "seq")

    # Creation counter for deterministic tiebreaks: id() addresses vary
    # between runs (and between isolated vs full-suite pytest runs), which
    # made equal-weight merge order — and so the depth assignment — depend on
    # memory layout. A monotonic seq makes heap ordering a pure function of
    # the input, so the same weight multiset always yields the same tree.
    _counter = 0

    def __init__(self, weight: int, sym: str | None = None,
                 left: "_Node | None" = None, right: "_Node | None" = None):
        self.weight = weight
        self.sym = sym
        self.left = left
        self.right = right
        _Node._counter += 1
        self.seq = _Node._counter

    def __lt__(self, other: "_Node") -> bool:
        if self.weight != other.weight:
            return self.weight < other.weight
        # tiebreak: creation order (deterministic; see the seq comment above)
        return self.seq < other.seq


def huffman_lengths(weights: dict[str, int]) -> dict[str, int]:
    """Optimal prefix code, as codeword length per symbol.

    ``weights`` maps symbol -> positive weight (e.g. occurrence counts).
    Returns {symbol: bit length}.  A single symbol is the degenerate case:
    its only possible codeword is the empty string, so it gets length 0.
    Raises ``ValueError`` on an empty table or a non-positive weight.

    Builds the Huffman tree with a min-heap (O(V log V)), then walks it to
    record each leaf's depth — that depth is its codeword length.
    """
    if not weights:
        raise ValueError("weights must be non-empty")
    bad = [s for s, w in weights.items() if w <= 0]
    if bad:
        raise ValueError(f"non-positive weight for {bad[0]!r}")
    if len(weights) == 1:
        return {next(iter(weights)): 0}

    import heapq

    # Leaves are seeded in sorted-symbol order so the heap's initial contents
    # are a function of the weight multiset alone: with equal weights, dict
    # iteration order would otherwise decide which symbols end up shallow, and
    # the same distribution could yield different lengths on shuffled input.
    heap = [_Node(weights[s], s) for s in sorted(weights)]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, _Node(a.weight + b.weight, left=a, right=b))

    result: dict[str, int] = {}

    def dfs(node: _Node, depth: int) -> None:
        if node.sym is not None:
            result[node.sym] = depth
        else:
            dfs(node.left, depth + 1)
            dfs(node.right, depth + 1)

    dfs(heap[0], 0)
    return result


def huffman_decode(bits: str, lengths: dict[str, int]) -> list[str]:
    """Decode a canonical Huffman bit string given only the code lengths.

    ``lengths`` is as returned by :func:`huffman_lengths` (or any valid
    Kraft-equality table).  The canonical code is derived first: symbols
    are sorted by (length, symbol) and within each length bucket receive
    consecutive codes in lex order.  Decoding then walks ``bits`` left to
    right through a depth-indexed lookup, emitting a symbol whenever the
    accumulated bits hit a codeword.  Raises ``ValueError`` if the bit
    string ends mid-symbol (incomplete code).
    """
    if not lengths:
        if bits:
            raise ValueError("no codes defined for non-empty bit string")
        return []

    # canonical assignment: first code is 0; within each length bucket codes
    # are consecutive, and the next bucket starts at prev_code + 1 shifted
    codes: dict[str, tuple[int, int]] = {}  # symbol -> (code value, length)
    code = 0
    prev_len = 0
    for sym, ln in sorted(lengths.items(), key=lambda kv: (kv[1], kv[0])):
        code <<= ln - prev_len
        codes[sym] = (code, ln)
        code += 1
        prev_len = ln

    # depth-indexed decode table
    table: dict[int, dict[int, str]] = {}
    for sym, (c, ln) in codes.items():
        table.setdefault(ln, {})[c] = sym
    out: list[str] = []
    cur = 0
    pos = 0
    for ch in bits:
        if ch not in "01":
            raise ValueError(f"bad bit {ch!r}")
        cur = (cur << 1) | int(ch)
        pos += 1
        bucket = table.get(pos)
        if bucket is not None and cur in bucket:
            out.append(bucket[cur])
            cur = 0
            pos = 0
    if pos != 0:
        raise ValueError(f"trailing {pos} bits do not form a codeword")
    return out


def huffman_brute_lengths(weights: dict[str, int]) -> dict[str, int]:
    """Reference: enumerate every merge order, keep the min-cost one.

    A Huffman tree is exactly the product of a sequence of V-1 pair merges;
    this explores all such sequences — at each step pick an unordered pair
    of current nodes, merge them, recurse.  Costs are tracked per-leaf by
    depth (a leaf in a merged node is one level deeper after the merge), so
    total cost = sum weight * final depth.  Exponential in V, so tests keep
    V small.  Returns {symbol: depth} of the cheapest tree; ties keep the
    first sequence generated (deterministic pair order).
    """
    if not weights:
        raise ValueError("weights must be non-empty")
    syms = sorted(weights)
    total = sum(weights.values())
    best_depths: dict[str, int] | None = None
    best_cost: int | None = None

    def rec(
        nodes: list[tuple[int, frozenset[str]]], depths: dict[str, int]
    ) -> None:
        nonlocal best_cost, best_depths
        if len(nodes) == 1:
            cost = sum(weights[s] * d for s, d in depths.items())
            assert cost >= 0 and total > 0
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_depths = dict(depths)
            return
        # choose unordered pairs; dedupe by node-identity so two identical
        # weight nodes still merge as one choice, not two
        seen: set[tuple[frozenset[str], frozenset[str]]] = set()
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                a, b = nodes[i], nodes[j]
                key = tuple(sorted((a[1], b[1]), key=repr))
                if key in seen:
                    continue
                seen.add(key)
                rest = [n for k, n in enumerate(nodes) if k not in (i, j)]
                merged = (a[0] + b[0], a[1] | b[1])
                d2 = dict(depths)
                for s in merged[1]:
                    d2[s] += 1
                rec(rest + [merged], d2)

    rec(
        [(weights[s], frozenset([s])) for s in syms],
        {s: 0 for s in syms},
    )
    assert best_depths is not None
    return best_depths
