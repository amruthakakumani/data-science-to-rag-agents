"""Step 7, Part B: two methods, the same questions. Could the gap between them be luck?

Comparing right and wrong answers this way is known as McNemar's test, after
Quinn McNemar's 1947 paper in Psychometrika.
"""

import numpy as np
from bootstrap import interval


def won_and_lost(ours, theirs):
    """Questions only we got right, and questions only they got right."""
    pairs = list(zip(ours, theirs, strict=True))
    return sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)


def p_value(won, lost, flips=100_000, seed=0):
    """How often equally good methods would show a gap at least this large, either way.

    Questions that both got right, or both got wrong, say nothing about which is
    better. For each of the others, flip a coin to decide who got it right.
    """
    questions = won + lost
    rng = np.random.default_rng(seed)
    heads = rng.binomial(questions, 0.5, flips)  # coins won in each round of flips
    gaps = abs(2 * heads - questions)
    as_large = np.count_nonzero(gaps >= abs(won - lost))
    # The real result counts as one more round, so p is never exactly zero.
    return (as_large + 1) / (flips + 1)


def compare(ours, theirs):
    """The gap in points with its 95% interval, the questions won and lost, and the p-value."""
    won, lost = won_and_lost(ours, theirs)
    gaps = [int(a) - int(b) for a, b in zip(ours, theirs, strict=True)]
    low, high = interval(gaps)
    return {
        "gap": 100 * sum(gaps) / len(gaps),
        "low": 100 * low,
        "high": 100 * high,
        "won": won,
        "lost": lost,
        "p": p_value(won, lost),
    }
