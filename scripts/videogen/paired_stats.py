"""Exact paired tests for a small A/B: the sign test and the Wilcoxon signed-rank test (#1562).

Both are two-sided and exact, with the standard library only. Pairs with a
difference of zero (ties) are dropped, as both tests define them.

- `sign_test(wins, losses)`: under the null each non-tied pair is a fair coin,
  so p = 2 * P(X <= min(wins, losses)) for X ~ Binomial(wins + losses, 1/2),
  capped at 1. 14 wins and 4 losses give p = 0.0309.
- `wilcoxon(diffs)`: rank the absolute differences (ties get their average
  rank), sum the ranks of the positive differences (W+), and compare W+ with
  its exact null distribution: every pair's sign is a fair coin. The
  distribution is built by counting over the ranks, so tied ranks are exact
  too (the ranks are doubled to stay whole numbers).

The differences are `fractions.Fraction`, so a tie is an exact tie, never a
float rounding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction


def sign_test(wins: int, losses: int) -> float:
    """The two-sided exact sign-test p-value. 1.0 when there is no pair."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = Fraction(sum(math.comb(n, i) for i in range(k + 1)), 2**n)
    return float(min(Fraction(1), 2 * tail))


def doubled_ranks(values: Sequence[Fraction]) -> list[int]:
    """2 x the average rank of each value (1 = smallest), so ties stay whole."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        # Ranks i+1 .. j+1 share their mean, (i + j + 2) / 2; doubled: i + j + 2.
        for k in range(i, j + 1):
            ranks[order[k]] = i + j + 2
        i = j + 1
    return ranks


def wilcoxon(diffs: Sequence[Fraction]) -> tuple[Fraction, int, float]:
    """(W+, the pairs kept, the two-sided exact p-value). Zeros are dropped."""
    kept = [d for d in diffs if d != 0]
    n = len(kept)
    if n == 0:
        return Fraction(0), 0, 1.0
    ranks = doubled_ranks([abs(d) for d in kept])
    w2 = sum(r for r, d in zip(ranks, kept, strict=True) if d > 0)
    # counts[s]: how many of the 2**n sign patterns give doubled W+ == s.
    counts = [0] * (sum(ranks) + 1)
    counts[0] = 1
    for r in ranks:
        for s in range(len(counts) - 1, r - 1, -1):
            counts[s] += counts[s - r]
    total = 2**n
    low = Fraction(sum(counts[: w2 + 1]), total)
    high = Fraction(sum(counts[w2:]), total)
    p = min(Fraction(1), 2 * min(low, high))
    return Fraction(w2, 2), n, float(p)
