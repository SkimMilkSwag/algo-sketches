"""Bit manipulation toolkit — popcount, reverse bits, power-of-two checks.

The operations every systems-flavoured algorithm needs, implemented WITHOUT
built-ins where the built-in is the interesting cross-check:

  - ``popcount(x)``: number of set bits. Three implementations side by side:
    the Kernighan loop (x &= x-1 per set bit), the byte-parallel SWAR trick
    (mask-and-add in 8-bit lanes), and ``int.bit_count()`` (Python 3.10+, the
    hardware-backed reference). All three must agree on random 64-bit values.

  - ``reverse_bits(x, width)``: reverse the low ``width`` bits. Loop version
    (bit by bit) vs the divide-and-conquer swap version (swap 1-bit neighbours,
    then 2-bit pairs, then 4-bit groups...) — O(width) vs O(log width). The
    cross-check pins them equal on random values.

  - ``is_power_of_two(x)``: x > 0 and x & (x-1) == 0. The classic trick, with
    the off-by-one cases pinned (0 is NOT a power of two; negatives aren't).

  - ``next_power_of_two(x)``: smallest 2^k >= x. Implemented via the SWAR
    "fill right of the highest set bit, then add one" cascade — the same trick
    hardware uses. Cross-checked against a loop.

  - ``bit_range(x, lo, hi)``: extract bits [lo, hi] inclusive — mask-and-shift.

Why a separate module: these five operations show up scattered through the repo
(Fenwick trees use lowbit, N-Queens uses masks, quickselect randomises). Having
them in one tested place, with the hardware/built-in as the reference, is the
teaching value — and the SWAR cascades are the kind of thing you only remember
after writing them twice.

Public surface: popcount, reverse_bits, is_power_of_two, next_power_of_two,
bit_range, BitToolkitError.

Time O(1) or O(width) per op. Space O(1).
"""

from __future__ import annotations

__all__ = [
    "popcount",
    "reverse_bits",
    "is_power_of_two",
    "next_power_of_two",
    "bit_range",
    "BitToolkitError",
]


class BitToolkitError(ValueError):
    """Bad input: negative width, hi < lo, etc."""


def popcount(x: int) -> int:
    """Number of set bits in ``x`` (non-negative). Kernighan's loop. O(set bits).

    ``x &= x - 1`` clears the lowest set bit each iteration, so the loop runs
    once per set bit — faster than scanning all 64 when the value is sparse.
    """
    if x < 0:
        raise BitToolkitError(f"negative input {x}")
    count = 0
    while x:
        x &= x - 1
        count += 1
    return count


def popcount_swar(x: int) -> int:
    """Byte-parallel popcount (SWAR): mask-and-add across 8-bit lanes. O(1) fixed.

    The classic bit-hack: add shifted masks so each byte lane holds its own
    popcount (<= 8, fits in a byte), then fold the lanes together. No loop over
    bits — constant work regardless of how many bits are set.
    """
    if x < 0:
        raise BitToolkitError(f"negative input {x}")
    x -= (x >> 1) & 0x5555555555555555
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    # The multiply folds all 8 byte lanes into the top byte; mask to 8 bits
    # (the product is up to 128 bits wide, so >> 56 alone leaves extra bits).
    return ((x * 0x0101010101010101) >> 56) & 0xFF


def popcount_builtin(x: int) -> int:
    """Hardware reference: int.bit_count() (Python 3.10+)."""
    return x.bit_count()


def reverse_bits(x: int, width: int) -> int:
    """Reverse the low ``width`` bits of ``x``. Loop version, O(width).

    Bit i of the result is bit (width-1-i) of the input, within the window.
    Bits above ``width`` are ignored (not reversed, not cleared — masked out
    by the caller if needed).
    """
    if width <= 0:
        raise BitToolkitError(f"width must be positive, got {width}")
    out = 0
    for i in range(width):
        if (x >> i) & 1:
            out |= 1 << (width - 1 - i)
    return out


def reverse_bits_divide(x: int, width: int) -> int:
    """Divide-and-conquer reversal: swap adjacent bit groups of growing size. O(log width).

    The standard mask cascade (the one hardware shifters implement): at each
    level, every ``step``-bit group swaps with its neighbour — first 1-bit
    neighbours, then 2-bit pairs, then 4-bit groups... Each level doubles the
    swap distance; after ceil(log2(width)) levels every bit sits at its mirror.

    Non-power-of-two widths are handled by padding to the next power of two
    (the pad bits are zero, so they reverse to zero and get masked off) — the
    cascade's pair arithmetic only works on complete power-of-two windows.
    """
    if width <= 0:
        raise BitToolkitError(f"width must be positive, got {width}")
    # Pad up to a power of two so every level has complete pairs.
    pw = 1
    while pw < width:
        pw *= 2
    x &= (1 << pw) - 1
    step = 1
    while step < pw:
        m_lo = 0
        m_hi = 0
        covered = 0
        i = 0
        while i + 2 * step <= pw:
            m_lo |= ((1 << step) - 1) << i                 # low half of each pair
            m_hi |= ((1 << step) - 1) << (i + step)        # high half of each pair
            covered |= ((1 << 2 * step) - 1) << i          # all bits in complete pairs
            i += 2 * step
        swapped = ((x & m_hi) >> step) | ((x & m_lo) << step)
        x = (x & ~covered) | swapped
        step *= 2
    # The reversed window now sits at the TOP of the padded value; shift it
    # back down and drop the pad bits.
    return (x >> (pw - width)) & ((1 << width) - 1)


def is_power_of_two(x: int) -> bool:
    """True when ``x`` is a positive power of two. The x & (x-1) == 0 trick."""
    return x > 0 and (x & (x - 1)) == 0


def next_power_of_two(x: int) -> int:
    """Smallest 2^k >= ``x`` (for x >= 1; next_power_of_two(0) == 1 by convention).

    SWAR cascade: propagate the highest set bit rightward through all positions
    below it (or >> 1, >> 2, >> 4, ... masks), then add one. O(log width) fixed
    steps regardless of magnitude.
    """
    if x < 0:
        raise BitToolkitError(f"negative input {x}")
    if x == 0:
        return 1
    y = x - 1
    for shift in (1, 2, 4, 8, 16, 32):
        y |= y >> shift
    return y + 1


def next_power_of_two_loop(x: int) -> int:
    """Loop reference: double until >= x. O(log answer)."""
    if x < 0:
        raise BitToolkitError(f"negative input {x}")
    p = 1
    while p < x:
        p *= 2
    return p


def bit_range(x: int, lo: int, hi: int) -> int:
    """Bits [lo, hi] inclusive of ``x``, right-aligned. Mask-and-shift. O(1)."""
    if lo < 0 or hi < lo:
        raise BitToolkitError(f"bad range [{lo}, {hi}]")
    width = hi - lo + 1
    mask = (1 << width) - 1
    return (x >> lo) & mask