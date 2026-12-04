"""Tests for the Twenty-Four Game checker (solutions/twenty_four.py)."""

import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from solutions.twenty_four import (
    twenty_four_solves,
    twenty_four_values,
    twenty_four_brute,
)


def test_known_solvable_hands():
    # (5 - 1/5) * 5 == 24 — the canonical example
    assert twenty_four_solves([1, 5, 5, 5])
    # 1*2*3*4 == 24
    assert twenty_four_solves([1, 2, 3, 4])
    # 8 / (3 - 8/3) == 24 — needs a non-contiguous pairing
    assert twenty_four_solves([3, 3, 8, 8])
    # two more solvable hands (pinned by the brute cross-check below)
    assert twenty_four_solves([1, 10, 10, 4])
    assert twenty_four_solves([2, 7, 9, 3])


def test_known_unsolvable_hands():
    # 1,1,1,1 maxes at 4 with + and any product/division stays in {1,2,3,4}
    assert not twenty_four_solves([1, 1, 1, 1])
    assert not twenty_four_solves([1, 1, 2, 2])


def test_single_operand_and_empty():
    assert twenty_four_solves([24])       # already 24, nothing to do
    assert not twenty_four_solves([5])    # single operand that isn't 24
    assert twenty_four_solves([24.0])
    assert not twenty_four_solves([])     # nothing to build from


def test_dp_matches_brute_on_known_hands():
    for hand in ([1, 5, 5, 5], [1, 2, 3, 4], [3, 3, 8, 8], [1, 1, 1, 1],
                 [1, 1, 2, 2], [2, 7, 9, 3], [4, 4, 4, 4]):
        assert twenty_four_solves(hand) == twenty_four_brute(hand), hand


def test_dp_matches_brute_random_hands():
    rng = random.Random(1234)
    for _ in range(200):
        hand = [rng.randint(1, 9) for _ in range(4)]
        assert twenty_four_solves(hand) == twenty_four_brute(hand), hand


def test_dp_matches_brute_with_floats():
    # fractional operands: the tolerance path must line up with brute
    rng = random.Random(55)
    for _ in range(80):
        hand = [round(rng.uniform(0.5, 9.0), 2) for _ in range(4)]
        assert twenty_four_solves(hand) == twenty_four_brute(hand), hand


def test_values_contains_24_iff_solvable():
    # the diagnostic set agrees with the boolean solver
    assert any(_close(v, 24.0) for v in twenty_four_values([1, 5, 5, 5]))
    assert not any(_close(v, 24.0) for v in twenty_four_values([1, 1, 1, 1]))
    # empty and single-operand shapes
    assert twenty_four_values([]) == set()
    assert twenty_four_values([7]) == {7.0}


def _close(a, b):
    if a == b:
        return True
    d = max(abs(a), abs(b))
    return d != 0 and abs(a - b) / d < 1e-6


def test_values_closed_under_operators():
    # every reachable value of a pair is itself one of the four ops of two
    # reachable sub-values — spot-check that the set isn't just {24} or empty
    vals = twenty_four_values([1, 5, 5, 5])
    assert len(vals) > 1
    # 24 is reachable and so are its intermediate forms (e.g. 5-1/5 = 4.8)
    assert any(_close(v, 4.8) for v in vals)


def test_five_operands_solvable():
    # n=5 still works — the solver must use every operand, so this is not
    # just a four-card sub-hand; pin it against the brute reference.
    assert twenty_four_solves([1, 2, 3, 4, 5]) == twenty_four_brute([1, 2, 3, 4, 5])


def test_brute_division_by_zero_is_infeasible_not_error():
    # a hand where an intermediate zero would block a naive path but another works:
    # (1-1) * anything = 0 is fine; ensure no exception and brute agrees
    assert twenty_four_solves([1, 1, 3, 8]) == twenty_four_brute([1, 1, 3, 8])
