"""scripts/videogen/paired_stats.py: the exact sign and Wilcoxon tests (#1562).

Known absolutes: the sign-test values are binomial sums worked by hand, and
the Wilcoxon values came from scipy 1.18.1 `wilcoxon(d, method="exact")`
(run once in another venv; scipy is not a dependency here). A brute-force
count over every sign pattern checks the tied-rank case, which scipy's exact
method does not cover.
"""

from __future__ import annotations

import itertools
import math
import pathlib
import sys
from fractions import Fraction

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from videogen import paired_stats


@pytest.mark.parametrize(
    ("wins", "losses", "p"),
    [
        (14, 4, 2 * 4048 / 2**18),  # 0.0309: the review's example
        (18, 0, 2 / 2**18),
        (9, 9, 1.0),
        (5, 0, 2 / 32),
        (0, 0, 1.0),
        (3, 1, 2 * 5 / 16),  # 0.625
    ],
)
def test_the_sign_test(wins, losses, p) -> None:
    assert paired_stats.sign_test(wins, losses) == pytest.approx(p, abs=1e-12)


def test_14_of_18_rounds_to_0_031() -> None:
    assert round(paired_stats.sign_test(14, 4), 3) == 0.031


@pytest.mark.parametrize(
    ("diffs", "w_plus", "p"),
    [
        ([1, 2, 3, 4, 5, -6, 7, 8, 9, 10], 49, 0.02734375),
        ([0.5, -1, 2, 3, -4, 5, 6, 7, 8, 9, -10, 11, 12, 13], 87, 0.029541015625),
        ([1, 2, 3, 4, 5], 15, 0.0625),
    ],
)
def test_wilcoxon_matches_scipy_exact(diffs, w_plus, p) -> None:
    got_w, kept, got_p = paired_stats.wilcoxon([Fraction(d) for d in diffs])
    assert got_w == w_plus
    assert kept == len(diffs)
    assert got_p == pytest.approx(p, abs=1e-12)


def brute_force(diffs: list[Fraction]) -> float:
    kept = [d for d in diffs if d != 0]
    ranks = paired_stats.doubled_ranks([abs(d) for d in kept])
    w = sum(r for r, d in zip(ranks, kept, strict=True) if d > 0)
    sums = [
        sum(r for r, s in zip(ranks, signs, strict=True) if s)
        for signs in itertools.product([False, True], repeat=len(kept))
    ]
    low = sum(s <= w for s in sums) / len(sums)
    high = sum(s >= w for s in sums) / len(sums)
    return min(1.0, 2 * min(low, high))


def test_wilcoxon_with_tied_ranks_and_zeros_matches_a_brute_force_count() -> None:
    diffs = [
        Fraction(1, 7),
        Fraction(1, 7),
        Fraction(-1, 7),
        Fraction(2, 9),
        Fraction(0),
        Fraction(-1, 3),
        Fraction(1, 3),
        Fraction(1, 2),
        Fraction(0),
        Fraction(2, 7),
        Fraction(1, 7),
        Fraction(3, 8),
    ]
    _, kept, p = paired_stats.wilcoxon(diffs)
    assert kept == 10
    assert p == pytest.approx(brute_force(diffs), abs=1e-12)


def test_doubled_ranks_average_ties() -> None:
    # Values 1, 1, 2, 3, 3, 3 -> ranks 1.5, 1.5, 3, 5, 5, 5.
    vals = [Fraction(v) for v in (3, 1, 2, 3, 1, 3)]
    assert paired_stats.doubled_ranks(vals) == [10, 3, 6, 10, 3, 10]


def test_all_ties_give_p_one() -> None:
    assert paired_stats.wilcoxon([Fraction(0)] * 5) == (Fraction(0), 0, 1.0)


def test_the_sign_test_is_a_binomial_tail() -> None:
    n, k = 18, 4
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    assert paired_stats.sign_test(14, 4) == pytest.approx(2 * tail)
