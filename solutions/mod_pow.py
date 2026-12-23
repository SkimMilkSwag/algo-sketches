"""Modular exponentiation — square-and-multiply with negative-exponent handling.

The repo uses ``pow(a, b, m)`` everywhere; this module implements the algorithm
UNDERNEATH it and adds the part pow() hides: NEGATIVE exponents (modular
inverses via Fermat), plus the step-by-step trace that shows square-and-multiply
actually working.

  - ``pow_mod(base, exp, mod)``: square-and-multiply. O(log exp) multiplications
    instead of exp-1. Binary exponentiation: walk the bits of exp from MSB to
    LSB, squaring every step and multiplying by the base when the bit is set.
    Raises ZeroDivisionError-shaped errors for mod <= 1 (nothing to reduce mod).

  - ``pow_mod_traced(base, exp, mod)``: same answer plus the per-bit trace —
    list of (bit, accumulator) pairs. The teaching hook: you SEE the squaring
    chain that makes O(log n) possible.

  - ``mod_inverse(a, m)``: inverse of a mod m via Fermat's little theorem
    (a^(m-2) mod m, requires m prime) — or extended Euclid for general m.
    The negative-exponent use case: pow_mod(a, -k, m) = inverse^k.

  - ``pow_mod_negative(base, exp, mod)``: exp < 0 supported by inverting first.
    Raises ValueError when the base has no inverse (gcd(a, m) != 1).

  - ``totient(n)`` / ``extended_gcd(a, b)``: the number-theory helpers mod_inverse
    and the gcd check need. O(log n) each.

Why a separate module: pow(a, b, m) is one builtin call, but square-and-multiply
is THE algorithm behind every modular-exponentiation context (RSA, Diffie-Hellman,
Fermat tests), and negative exponents are where implementations diverge. The
traced variant makes the binary walk visible.

Public surface: pow_mod, pow_mod_traced, mod_inverse, pow_mod_negative,
extended_gcd, totient, ModPowError.

Time O(log exp) per exponentiation. Space O(1) (O(log exp) for the trace).
"""

from __future__ import annotations

__all__ = [
    "pow_mod",
    "pow_mod_traced",
    "mod_inverse",
    "pow_mod_negative",
    "extended_gcd",
    "totient",
    "ModPowError",
]


class ModPowError(ValueError):
    """Bad parameters: mod <= 1, or no inverse when one is required."""


def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """(g, x, y) with a*x + b*y = g = gcd(a, b). Iterative Euclid. O(log min(a,b))."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t


def totient(n: int) -> int:
    """Euler's totient: count of k in [1, n] with gcd(k, n) = 1. O(n log n) by factising.

    Trial-division factorisation then the product formula n * prod(1 - 1/p).
    Fine for the sizes tests use; not a primality test.
    """
    if n < 1:
        raise ModPowError(f"totient needs n >= 1, got {n}")
    result = n
    m = n
    p = 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            result -= result // p
        p += 1 if p == 2 else 2
    if m > 1:
        result -= result // m
    return result


def pow_mod(base: int, exp: int, mod: int) -> int:
    """base^exp mod mod via square-and-multiply. O(log exp).

    Walks exp's bits MSB-first: square the accumulator every bit, multiply by
    the base when the bit is 1. The negative-exponent case raises ModPowError —
    use pow_mod_negative for that (it needs an inverse first).
    """
    if mod <= 1:
        raise ModPowError(f"mod must be > 1, got {mod}")
    if exp < 0:
        raise ModPowError(f"negative exponent {exp}: use pow_mod_negative")
    base %= mod
    result = 1
    for bit in bin(exp)[2:] or "0":              # MSB-first binary digits ('0b' prefix is 2 chars)
        result = (result * result) % mod          # square every step
        if bit == "1":
            result = (result * base) % mod        # multiply when the bit is set
    return result


def pow_mod_traced(base: int, exp: int, mod: int) -> tuple[int, list[tuple[str, int]]]:
    """Same as pow_mod, plus the per-bit trace [(bit, accumulator_after), ...].

    The trace shows the squaring chain: each entry is one binary digit of exp
    and the accumulator after processing it. len(trace) == bit_length(exp).
    """
    if mod <= 1:
        raise ModPowError(f"mod must be > 1, got {mod}")
    if exp < 0:
        raise ModPowError(f"negative exponent {exp}: use pow_mod_negative")
    base %= mod
    result = 1
    trace: list[tuple[str, int]] = []
    for bit in bin(exp)[2:] or "0":
        result = (result * result) % mod
        if bit == "1":
            result = (result * base) % mod
        trace.append((bit, result))
    return result, trace


def mod_inverse(a: int, m: int) -> int:
    """Inverse of a mod m via extended Euclid. Raises ModPowError when gcd(a, m) != 1.

    The general-m version (works for composite m too — Fermat's a^(m-2) only
    works for prime m, and extended Euclid doesn't care).
    """
    if m <= 1:
        raise ModPowError(f"mod must be > 1, got {m}")
    g, x, _ = extended_gcd(a % m, m)
    if g != 1:
        raise ModPowError(f"{a} has no inverse mod {m} (gcd = {g})")
    return x % m


def pow_mod_negative(base: int, exp: int, mod: int) -> int:
    """base^exp mod mod for ANY integer exp. Negative exponents invert first.

    a^(-k) = (a^-1)^k. The inverse exists iff gcd(a, m) = 1 — otherwise
    ModPowError. Positive exp delegates to pow_mod.
    """
    if exp >= 0:
        return pow_mod(base, exp, mod)
    inv = mod_inverse(base, mod)
    return pow_mod(inv, -exp, mod)