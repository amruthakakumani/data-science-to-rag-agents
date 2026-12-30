"""Step 6, extra check: was Part B's split unlucky? Choose and check again on many random halves.

This was decided after seeing Part B, so it is exploratory.
"""

import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from choose_settings import K1, USUAL, B, choose, load, places_for


def every_place(questions, documents, settings):
    """For each pair of settings, where every question's own abstract came."""
    jobs = [(questions, documents, k1, b) for k1, b in settings]
    with ProcessPoolExecutor() as pool:
        return dict(zip(settings, pool.map(places_for, jobs)))


def share_right(places, chosen_questions):
    return sum(places[i] == 1 for i in chosen_questions) / len(chosen_questions)


def try_split(places, seed):
    """Choose on a random half. Return the pair and its lead over the usual one on both halves."""
    order = list(range(len(places[USUAL])))
    random.Random(seed).shuffle(order)
    middle = len(order) // 2
    first, second = order[:middle], order[middle:]
    pair = choose({s: share_right(p, first) for s, p in places.items()})
    leads = [share_right(places[pair], h) - share_right(places[USUAL], h) for h in (first, second)]
    return pair, *leads


if __name__ == "__main__":
    rows = load()
    places = every_place(
        [r["question"] for r in rows], [r["abstract"] for r in rows], list(product(K1, B))
    )
    splits = [try_split(places, seed) for seed in range(1000)]
    print("Average over 1,000 random halves, chosen pair minus usual pair:")
    print(f"  on the half used for choosing: {sum(s[1] for s in splits) * 100 / 1000:+.2f} points")
    print(f"  on the other half:             {sum(s[2] for s in splits) * 100 / 1000:+.2f} points")
    results = Counter((s[2] > 1e-9) - (s[2] < -1e-9) for s in splits)
    print(f"On the other half: better {results[1]}, same {results[0]}, worse {results[-1]}")
    print(f"As bad as Part B (-1.2 points or worse): {sum(s[2] < -0.0119 for s in splits)}")
    print("Pairs chosen most often:")
    for (k1, b), n in Counter(s[0] for s in splits).most_common(5):
        print(f"  k1={k1}, b={b}: {n}")
    print("Recall@1 on all 1,000 questions, best five pairs and the usual one:")
    everyone = {s: share_right(p, range(1000)) for s, p in places.items()}
    for s in [*sorted(everyone, key=everyone.get, reverse=True)[:5], USUAL]:
        print(f"  k1={s[0]}, b={s[1]}: {everyone[s]:.3f}")
