"""Put a 95% interval on the scores from Steps 2, 3, 4 and 6."""

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "06_bm25"), str(ROOT)]
from bootstrap import interval
from compare import bm25, load, shared_words, step, tfidf


def search_places(rows):
    """Where each question's own abstract came, for every search so far."""
    data = [r["question"] for r in rows], [r["abstract"] for r in rows]
    return {
        "Step 2: shared words": shared_words(*data),
        "Step 3: TF-IDF": tfidf(*data),
        "Step 3: best mix": tfidf(*data, count_repeats=False),
        "Step 6: BM25": bm25(*data),
    }


def describe(name, results):
    low, high = interval(results)
    score = sum(results) / len(results)
    return f"{name:32}{score:6.3f}  ({low:.3f} to {high:.3f})  {len(results):5} questions"


if __name__ == "__main__":
    rows = load()
    places = search_places(rows)
    for k in (1, 5):
        for name, found in places.items():
            print(describe(f"{name}, recall@{k}", [p <= k for p in found]))
    classifier = step("04_first_classifier/classify.py")
    _, _, answers, predicted = classifier.predict(rows)
    print(describe("Step 4: classifier", (predicted == answers).tolist()))
    print(describe("Step 4: always yes", (answers == classifier.LABELS.index("yes")).tolist()))
