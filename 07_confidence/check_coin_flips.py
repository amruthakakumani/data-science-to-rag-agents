"""Does the coin-flip test behave? Try it on made-up comparisons where the truth is known."""

from functools import cache
from math import comb

import numpy as np

TRUE_GAPS = [0, 0.015, 0.03]
SIZES = [200, 500, 1000, 5000]
DIFFER = 0.05  # share of questions where only one method is right


@cache
def exact_p(won, lost):
    """coin_flips.p_value without the flipping: count the outcomes directly.

    Out of 2 ** n equally likely outcomes, count those at least as lopsided. It
    gives the same answer, and is quick enough to repeat thousands of times.
    """
    n, most = won + lost, max(won, lost)
    one_side = sum(comb(n, k) for k in range(most, n + 1))
    return min(1.0, 2 * one_side / 2**n)


def share_noticed(true_gap, size, tests=2000, seed=0):
    """Share of made-up comparisons with a p-value below 0.05."""
    win, lose = (DIFFER + true_gap) / 2, (DIFFER - true_gap) / 2
    rng = np.random.default_rng(seed)
    results = rng.multinomial(size, [win, lose, 1 - DIFFER], tests)
    return float(np.mean([exact_p(int(w), int(x)) < 0.05 for w, x, _ in results]))


if __name__ == "__main__":
    print("How often the test says the gap is real (p below 0.05)")
    print("true gap    " + "".join(f"{n:>6} questions" for n in SIZES))
    for gap in TRUE_GAPS:
        found = "".join(f"{share_noticed(gap, n):16.1%}" for n in SIZES)
        print(f"{100 * gap:4.1f} points {found}")
