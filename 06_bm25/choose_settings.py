"""Step 6, Part B: choose BM25's settings on half the questions, then check them on the rest."""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compare import bm25, load, recall, wins

K1 = [0, 0.5, 1.5, 3, 10]
B = [0, 0.25, 0.5, 0.75, 1]
USUAL = (1.5, 0.75)


def places_for(job):
    return bm25(*job)


def score_settings(questions, documents, settings):
    """Recall@1 for each pair of settings. Every abstract can be found, whichever half is used."""
    jobs = [(questions, documents, k1, b) for k1, b in settings]
    with ProcessPoolExecutor() as pool:
        return {s: recall(p, 1) for s, p in zip(settings, pool.map(places_for, jobs))}


def choose(scores):
    """The highest score wins. A tie goes to the pair closest to the usual settings.

    Distance is counted in steps along each list, because k1 and b use different scales.
    """

    def steps_away(pair):
        return abs(K1.index(pair[0]) - K1.index(USUAL[0])) + abs(B.index(pair[1]) - B.index(USUAL[1]))

    return min(scores, key=lambda pair: (-scores[pair], steps_away(pair), pair))


def run(questions, documents, half):
    """Choose on questions before `half`. The later ones are scored for two pairs only."""
    table = score_settings(questions[:half], documents, list(product(K1, B)))
    chosen = choose(table)
    # bm25 expects question i to belong to document i, so move the later half to the front.
    order = [*range(half, len(documents)), *range(half)]
    check = questions[half:], [documents[i] for i in order]
    ours, usual = bm25(*check, *chosen), bm25(*check, *USUAL)
    return {
        "table": table,
        "chosen": chosen,
        "chosen on second half": recall(ours, 1),
        "usual on second half": recall(usual, 1),
        "won and lost": wins(ours, usual),
    }


if __name__ == "__main__":
    rows = load()
    result = run([r["question"] for r in rows], [r["abstract"] for r in rows], half=500)
    print("Recall@1 on the first 500 questions")
    print("   k1  " + "".join(f"b={b:<6}" for b in B))
    for k1 in K1:
        print(f"{k1:5}  " + "".join(f"{result['table'][k1, b]:<8.3f}" for b in B))
    for name in ("chosen", "chosen on second half", "usual on second half", "won and lost"):
        print(f"{name}: {result[name]}")
