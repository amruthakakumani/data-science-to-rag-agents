"""Which part of TF-IDF helps, and which part hurts? Switch the parts on one at a time."""

import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from search import rarity, words

from get_data import load


def recall(questions, documents, use_rarity, use_counts, use_length, ks=(1, 5)):
    idf = rarity(documents)
    index = []
    for document in documents:
        counts = Counter(words(document))
        weights = {
            w: (n if use_counts else 1) * (idf[w] if use_rarity else 1) for w, n in counts.items()
        }
        length = math.sqrt(sum(v * v for v in weights.values())) if use_length else 1
        index.append({w: v / length for w, v in weights.items()})
    hits = dict.fromkeys(ks, 0)
    for i, question in enumerate(questions):
        wanted = {w: (idf.get(w, 0) if use_rarity else 1) for w in set(words(question))}
        scores = [sum(v * d.get(w, 0) for w, v in wanted.items()) for d in index]
        order = sorted(range(len(documents)), key=lambda j: -scores[j])
        for k in ks:
            hits[k] += i in order[:k]
    return [hits[k] / len(questions) for k in ks]


if __name__ == "__main__":
    rows = load()
    data = [r["question"] for r in rows], [r["abstract"] for r in rows]
    print("rarity counts length  recall@1 recall@5")
    for parts in [(0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]:
        print("{:6} {:6} {:6}  {:8.3f} {:8.3f}".format(*parts, *recall(*data, *parts)))
