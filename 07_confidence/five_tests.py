"""Step 7, Part C: five tests give luck five chances. Measure that, and correct for it."""

import numpy as np
from check_coin_flips import exact_p
from coin_flips import won_and_lost

LIMIT = 0.05
# From Part B: questions won and lost in each comparison, in the order of the plan.
FOUND = {
    "TF-IDF - shared words": (69, 88),
    "best mix - shared words": (71, 18),
    "BM25 - best mix": (30, 15),
    "tuned BM25 - usual BM25": (2, 8),
    "classifier - always yes": (8, 4),
}
TRULY_BETTER = ("best mix - shared words", "BM25 - best mix")


def bonferroni(p_values):
    """Multiply each p-value by the number of tests."""
    return [min(1.0, p * len(p_values)) for p in p_values]


def holm(p_values):
    """Multiply the smallest p-value by the number of tests, the next by one less, and so on.

    A larger p-value can never end up below a smaller one, so once a test fails,
    every later test fails too.
    """
    corrected, largest = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        largest = max(largest, min(1.0, p_values[i] * (len(p_values) - rank)))
        corrected[i] = largest
    return corrected


METHODS = {"no correction": list, "Bonferroni": bonferroni, "Holm": holm}


def simulate(truly_better=(), rounds=10_000, seed=0):
    """For each method, which comparisons look real in each round: a row per round.

    The questions where the two differ are coin flips, fair unless the gap is real.
    """
    rng = np.random.default_rng(seed)
    differ = np.array([won + lost for won, lost in FOUND.values()])
    chance = [w / (w + x) if name in truly_better else 0.5 for name, (w, x) in FOUND.items()]
    won = rng.binomial(differ, chance, (rounds, len(FOUND)))
    p_values = [
        [exact_p(int(w), int(n - w)) for w, n in zip(row, differ, strict=True)] for row in won
    ]
    return {
        name: np.array([correct(row) for row in p_values]) < LIMIT
        for name, correct in METHODS.items()
    }


def check_counts(pairs):
    """Part B is worked out again, so the numbers typed in above cannot go stale."""
    found = {name: won_and_lost(*pair) for name, pair in pairs.items()}
    if found != FOUND:
        raise ValueError(f"Part B now gives {found}")


if __name__ == "__main__":
    from compare_steps import comparisons, load

    check_counts(comparisons(load()))
    bm25 = list(FOUND).index("BM25 - best mix")
    nothing, two_real = simulate(), simulate(TRULY_BETTER)
    print(f"{'':16}{'false alarm in five':>21}{'BM25 gap noticed':>19}")
    for name in METHODS:
        alarm = nothing[name].any(axis=1).mean()
        print(f"{name:16}{alarm:21.1%}{two_real[name][:, bm25].mean():19.1%}")

    p_values = [exact_p(won, lost) for won, lost in FOUND.values()]
    print(f"\n{'':26}{'p':>10}{'Bonferroni':>12}{'Holm':>10}")
    for name, *row in zip(FOUND, p_values, bonferroni(p_values), holm(p_values), strict=True):
        print(f"{name:26}{row[0]:10.5f}{row[1]:12.5f}{row[2]:10.5f}")
