"""Step 6, Part A: BM25 with its usual settings against the searches from Steps 2 and 3."""

import importlib.util
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from get_data import load


def step(path):
    """Load one step's code. Several steps have a search.py, so a plain import is ambiguous."""
    spec = importlib.util.spec_from_file_location(Path(path).parent.name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def place(scores, i):
    """Where document i comes in the results, from 1. Ties keep their original order."""
    above = sum(s > scores[i] for s in scores)
    return 1 + above + sum(s == scores[i] for s in scores[:i])


def shared_words(questions, documents):
    words = step("02_keyword_search/search.py").words
    sets = [words(d) for d in documents]
    return [place([len(words(q) & d) for d in sets], i) for i, q in enumerate(questions)]


def tfidf(questions, documents, count_repeats=True):
    """Step 3's search. Without repeats, it is the best mix that Step 3 found."""
    code = step("03_tfidf_search/search.py")
    idf = code.rarity(documents)

    def vector(text):
        return code.vector(text if count_repeats else " ".join(set(code.words(text))), idf)

    vectors = [vector(d) for d in documents]
    places = []
    for i, question in enumerate(questions):
        q = vector(question)
        places.append(place([code.similarity(q, d) for d in vectors], i))
    return places


def bm25(questions, documents, k1=1.5, b=0.75):
    search = step("06_bm25/search.py").BM25(documents, k1, b)
    return [place(search.scores(q), i) for i, q in enumerate(questions)]


def recall(places, k):
    return sum(p <= k for p in places) / len(places)


def wins(ours, theirs):
    """Questions only we put first, and questions only they put first."""
    pairs = Counter((a == 1, b == 1) for a, b in zip(ours, theirs))
    return pairs[True, False], pairs[False, True]


if __name__ == "__main__":
    rows = load()
    data = [r["question"] for r in rows], [r["abstract"] for r in rows]
    ours = bm25(*data)
    others = {
        "Step 2: shared words": shared_words(*data),
        "Step 3: TF-IDF": tfidf(*data),
        "Step 3: best mix": tfidf(*data, count_repeats=False),
    }
    print(f"{'':22}recall@1 recall@5  only BM25 right  only this right")
    print(f"{'BM25':22}{recall(ours, 1):8.3f} {recall(ours, 5):8.3f}")
    for name, places in others.items():
        gained, lost = wins(ours, places)
        print(f"{name:22}{recall(places, 1):8.3f} {recall(places, 5):8.3f} {gained:16} {lost:16}")
