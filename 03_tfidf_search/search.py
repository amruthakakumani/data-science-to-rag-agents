"""Step 3: search again, but let rare words count for more. TF-IDF from scratch."""

import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from get_data import load


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rarity(documents):
    """IDF: a word found in every document scores 0, a word found in one scores highest."""
    containing = Counter(w for d in documents for w in set(words(d)))
    return {w: math.log(len(documents) / n) for w, n in containing.items()}


def vector(text, idf):
    """Word -> count x rarity, scaled to length 1 so long texts get no advantage."""
    weights = {w: n * idf[w] for w, n in Counter(words(text)).items() if w in idf}
    length = math.sqrt(sum(v * v for v in weights.values())) or 1
    return {w: v / length for w, v in weights.items()}


def similarity(a, b):
    """Cosine similarity: 1 means the same direction, 0 means nothing in common."""
    if len(b) < len(a):
        a, b = b, a
    return sum(v * b[w] for w, v in a.items() if w in b)


def recall(questions, documents, ks):
    """Share of questions whose own abstract is in the top k, for each k."""
    idf = rarity(documents)
    document_vectors = [vector(d, idf) for d in documents]
    hits = dict.fromkeys(ks, 0)
    for i, question in enumerate(questions):
        q = vector(question, idf)
        scores = [similarity(q, d) for d in document_vectors]
        order = sorted(range(len(documents)), key=lambda j: -scores[j])
        for k in ks:
            hits[k] += i in order[:k]
    return {k: n / len(questions) for k, n in hits.items()}


if __name__ == "__main__":
    rows = load()
    result = recall([r["question"] for r in rows], [r["abstract"] for r in rows], ks=(1, 5))
    for k, value in result.items():
        print(f"recall@{k}: {value:.3f}")
