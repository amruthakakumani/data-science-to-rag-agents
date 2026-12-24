"""Step 2: the simplest search that could work. Count the words two texts share."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from get_data import load


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def rank(question, documents):
    """Document positions, best first. Ties keep their original order."""
    wanted = words(question)
    overlap = [len(wanted & words(d)) for d in documents]
    return sorted(range(len(documents)), key=lambda i: -overlap[i])


def recall_at(k, questions, documents):
    """Share of questions whose own abstract is in the top k."""
    document_words = [words(d) for d in documents]
    hits = 0
    for i, question in enumerate(questions):
        wanted = words(question)
        overlap = [len(wanted & d) for d in document_words]
        order = sorted(range(len(documents)), key=lambda j: -overlap[j])
        hits += i in order[:k]
    return hits / len(questions)


if __name__ == "__main__":
    rows = load()
    questions = [r["question"] for r in rows]
    abstracts = [r["abstract"] for r in rows]
    for k in (1, 5):
        print(f"recall@{k}: {recall_at(k, questions, abstracts):.3f}")
