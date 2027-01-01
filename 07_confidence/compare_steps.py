"""Step 7, Part B: which of the gaps found in Steps 2 to 6 could be luck?"""

from itertools import product

from coin_flips import compare
from earlier_scores import bm25, load, search_places, step

# Found on the path that earlier_scores sets up, so it has to come second.
from choose_settings import B, K1, USUAL, choose, score_settings  # isort: skip


def second_half(rows, half=500):
    """Step 6's tuned and usual settings, on the questions that were not used for tuning."""
    data = [r["question"] for r in rows], [r["abstract"] for r in rows]
    table = score_settings(data[0][:half], data[1], list(product(K1, B)))
    tuned = bm25(*data, *choose(table))[half:]
    usual = bm25(*data, *USUAL)[half:]
    return tuned, usual


def first(places):
    return [p == 1 for p in places]


def comparisons(rows):
    """The five pairs named in the plan, as right-or-wrong lists on the same questions."""
    words, tfidf, mix, best = (first(p) for p in search_places(rows).values())
    tuned, usual = (first(p) for p in second_half(rows))
    classifier = step("04_first_classifier/classify.py")
    _, _, answers, predicted = classifier.predict(rows)
    yes = (answers == classifier.LABELS.index("yes")).tolist()
    return {
        "TF-IDF - shared words": (tfidf, words),
        "best mix - shared words": (mix, words),
        "BM25 - best mix": (best, mix),
        "tuned BM25 - usual BM25": (tuned, usual),
        "classifier - always yes": ((predicted == answers).tolist(), yes),
    }


if __name__ == "__main__":
    print(f"{'':26}{'gap in points (95% interval)':32}{'won':>5}{'lost':>6}{'p':>10}")
    for name, pair in comparisons(load()).items():
        r = compare(*pair)
        gap = f"{r['gap']:+.1f} ({r['low']:+.1f} to {r['high']:+.1f})"
        print(f"{name:26}{gap:32}{r['won']:5}{r['lost']:6}{r['p']:10.5f}")
