"""Does a 95% interval really hold the truth 95% of the time? Try it where the truth is known."""

import numpy as np

TRUE_SCORES = [0.5, 0.95]
SIZES = [20, 200, 1000]


def fast_intervals(right, size, draws, rng):
    """bootstrap.interval for many right-or-wrong tests at once.

    Drawing `size` questions from a test where a share p is right gives a number
    of right answers that follows the binomial distribution, so there is no need
    to draw the questions one by one. A test checks that both ways agree.
    """
    averages = rng.binomial(size, right[:, None] / size, (len(right), draws)) / size
    return np.quantile(averages, [0.025, 0.975], axis=1)


def coverage(true_score, size, tests=2000, draws=2000, seed=0):
    """Share of made-up tests whose interval contains the true score."""
    rng = np.random.default_rng(seed)
    right = rng.binomial(size, true_score, tests)
    low, high = fast_intervals(right, size, draws, rng)
    return float(((low <= true_score) & (true_score <= high)).mean())


if __name__ == "__main__":
    print("How often the 95% interval holds the true score")
    print("true score  " + "".join(f"{n:>6} questions" for n in SIZES))
    for true_score in TRUE_SCORES:
        found = "".join(f"{coverage(true_score, n):16.1%}" for n in SIZES)
        print(f"{true_score:10}  {found}")
