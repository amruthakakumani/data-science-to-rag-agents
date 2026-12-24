"""Step 1: look at the data before modelling it. Standard library only."""

import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).parents[1]))
from get_data import load


def summarise(rows):
    lengths = [len(r["abstract"].split()) for r in rows]
    return {
        "rows": len(rows),
        "answers": Counter(r["answer"] for r in rows).most_common(),
        "missing": sum(not r["question"] or not r["abstract"] for r in rows),
        "duplicate_questions": len(rows) - len({r["question"] for r in rows}),
        "words_mean": mean(lengths),
        "words_median": median(lengths),
        "words_min": min(lengths),
        "words_max": max(lengths),
    }


if __name__ == "__main__":
    for name, value in summarise(load()).items():
        print(f"{name:20} {value}")
