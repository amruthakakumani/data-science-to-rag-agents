"""Step 7: how far could a score move with different questions? The bootstrap, from scratch."""

import numpy as np


def interval(results, draws=5000, seed=0):
    """A 95% interval for the average of `results`, one number per question.

    Draw as many questions as we have, allowing repeats, and average them. Do
    that many times. The middle 95% of those averages is the interval.
    """
    results = np.asarray(results, dtype=float)
    rng = np.random.default_rng(seed)
    averages = [rng.choice(results, len(results)).mean() for _ in range(draws)]
    low, high = np.quantile(averages, [0.025, 0.975])
    return float(low), float(high)
