"""Tests for Huffman coding (solutions/huffman.py)."""

import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from solutions.huffman import huffman_lengths, huffman_decode, huffman_brute_lengths


def _canonical_codes(lengths: dict[str, int]) -> dict[str, str]:
    """Independent canonical-code builder (test-side reference)."""
    codes: dict[str, str] = {}
    code = 0
    prev_len = 0
    for sym, ln in sorted(lengths.items(), key=lambda kv: (kv[1], kv[0])):
        code <<= ln - prev_len
        codes[sym] = format(code, "0" + str(ln) + "b") if ln else ""
        code += 1
        prev_len = ln
    return codes


def _encode(text: str, weights: dict[str, int]) -> str:
    lengths = huffman_lengths(weights)
    codes = _canonical_codes(lengths)
    return "".join(codes[ch] for ch in text)


def test_huffman_known_example():
    # classic CLRS-ish example: a=45 b=13 c=12 d=16 e=3 f=9 g=5 h=7
    w = {"a": 45, "b": 13, "c": 12, "d": 16, "e": 3, "f": 9, "g": 5, "h": 7}
    lengths = huffman_lengths(w)
    # total weighted cost must match the brute-force optimum
    brute = huffman_brute_lengths(w)
    assert sum(lengths[s] * w[s] for s in w) == sum(brute[s] * w[s] for s in w)
    # a is by far the heaviest: it must get the shortest code
    assert min(lengths.values()) == lengths["a"]
    # prefix-free property on the canonical codes
    codes = _canonical_codes(lengths)
    vals = sorted(codes.values())
    for i, v in enumerate(vals):
        for u in vals[i + 1 :]:
            assert not u.startswith(v), (v, u)


def test_huffman_lengths_match_brute_random():
    rng = random.Random(42)
    for trial in range(60):
        n = rng.randint(2, 7)
        w = {f"s{i}": rng.randint(1, 50) for i in range(n)}
        got = huffman_lengths(w)
        want = huffman_brute_lengths(w)
        # both must attain the same minimal weighted cost
        assert sum(got[s] * w[s] for s in w) == sum(want[s] * w[s] for s in w)


def test_huffman_determinism_and_tie_breaks():
    # equal weights: all symbols get the same or adjacent depths (balanced tree)
    w = {f"s{i}": 10 for i in range(5)}
    got = huffman_lengths(w)
    depths = set(got.values())
    assert max(depths) - min(depths) <= 1  # balanced: depths differ by at most 1
    # total cost must match brute-force optimum
    brute = huffman_brute_lengths(w)
    assert sum(got[s] * w[s] for s in w) == sum(brute[s] * w[s] for s in w)
    # running twice on shuffled input gives identical lengths
    a = huffman_lengths(dict(w))
    b = huffman_lengths(dict(reversed(list(w.items()))))
    assert a == b


def test_huffman_encode_decode_roundtrip():
    text = "mississippi"
    freq: dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    bits = _encode(text, freq)
    assert huffman_decode(bits, huffman_lengths(freq)) == list(text)

    # mixed-case / symbols beyond letters
    text2 = "aabbccdde" * 7 + "zq"
    freq2: dict[str, int] = {}
    for ch in text2:
        freq2[ch] = freq2.get(ch, 0) + 1
    bits2 = _encode(text2, freq2)
    assert huffman_decode(bits2, huffman_lengths(freq2)) == list(text2)


def test_huffman_roundtrip_random():
    rng = random.Random(7)
    for trial in range(30):
        alpha = "abc"
        text = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 120)))
        freq: dict[str, int] = {}
        for ch in text:
            freq[ch] = freq.get(ch, 0) + 1
        if len(freq) == 1:
            continue  # single-symbol code is empty string; skip round-trip
        bits = _encode(text, freq)
        assert huffman_decode(bits, huffman_lengths(freq)) == list(text)


def test_huffman_single_symbol():
    # the only possible code for one symbol is the empty string
    assert huffman_lengths({"a": 5}) == {"a": 0}
    # decoding with an all-zero-length table: every bit position is a
    # complete code, so each bit is one (empty-coded) symbol — degenerate
    # case we don't round-trip; just check no crash on empty input
    assert huffman_decode("", {"a": 0}) == []


def test_huffman_rejects_bad_input():
    import pytest

    with pytest.raises(ValueError):
        huffman_lengths({})
    with pytest.raises(ValueError):
        huffman_lengths({"a": 3, "b": 0})
    with pytest.raises(ValueError):
        huffman_lengths({"a": 3, "b": -2})


def test_huffman_decode_rejects_trailing_bits():
    # a=45,b=13,c=12,d=16,e=3,f=9,g=5,h=7 -> some lengths; encode 'ab' and
    # chop the last bit to force an incomplete final code
    w = {"a": 45, "b": 13, "c": 12, "d": 16, "e": 3, "f": 9, "g": 5, "h": 7}
    lengths = huffman_lengths(w)
    codes = _canonical_codes(lengths)
    bits = codes["a"] + codes["b"]
    assert len(bits) >= 2
    import pytest

    with pytest.raises(ValueError):
        huffman_decode(bits[:-1], lengths)


def test_huffman_prefix_free_and_kraft():
    rng = random.Random(99)
    for _ in range(40):
        n = rng.randint(2, 8)
        w = {f"x{i}": rng.randint(1, 30) for i in range(n)}
        lengths = huffman_lengths(w)
        codes = _canonical_codes(lengths)
        # prefix-free
        vals = sorted(codes.values())
        for i, v in enumerate(vals):
            assert not any(u.startswith(v) and u != v for u in vals[i + 1 :])
        # Kraft equality: sum 2^-len == 1 (full tree)
        kraft = sum(2 ** (-l) for l in lengths.values())
        assert abs(kraft - 1.0) < 1e-9
