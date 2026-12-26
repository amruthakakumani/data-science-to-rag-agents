"""Step 5: score the Step 4 classifier on many different splits, not just one."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
for folder in ("", "03_tfidf_search", "04_first_classifier", "05_cross_validation"):
    sys.path.insert(0, str(ROOT / folder))
from classify import LABELS, to_matrix, train
from folds import splits
from search import rarity

from get_data import load


def development_rows(rows, n_test=200, seed=0):
    """The 800 questions Step 4 trained on. Its 200 test questions stay out."""
    order = np.random.default_rng(seed).permutation(len(rows))
    return [rows[i] for i in order[n_test:]]


def score_fold(texts, y, training, test):
    """Train on one part and score the other, always next to the baseline."""
    # Word rarities come from the training texts only, so the test fold stays unseen.
    idf = rarity([texts[i] for i in training])
    x_train, x_test = (to_matrix([texts[i] for i in part], idf) for part in (training, test))
    weights, bias = train(x_train, y[training])
    predicted = (x_test @ weights + bias).argmax(axis=1)
    most_common = np.bincount(y[training]).argmax()
    accuracy, baseline = (predicted == y[test]).mean(), (y[test] == most_common).mean()
    return {
        "accuracy": float(accuracy),
        "baseline": float(baseline),
        "gain": float(accuracy - baseline),
        "recall": {
            label: float((predicted[y[test] == i] == i).mean()) for i, label in enumerate(LABELS)
        },
    }


def score_shuffle(job):
    texts, y, k, seed = job
    return [score_fold(texts, y, *parts) for parts in splits(y, k, seed)]


def run(rows, k=5, shuffles=10):
    texts = [r["question"] + " " + r["abstract"] for r in rows]
    y = np.array([LABELS.index(r["answer"]) for r in rows])
    with ProcessPoolExecutor() as pool:
        jobs = [(texts, y, k, seed) for seed in range(shuffles)]
        return [fold for folds in pool.map(score_shuffle, jobs) for fold in folds]


def summarise(folds):
    def spread(values):
        return {"mean": float(np.mean(values)), "low": min(values), "high": max(values)}

    return {
        "folds": len(folds),
        **{name: spread([f[name] for f in folds]) for name in ("accuracy", "baseline", "gain")},
        "recall": {label: spread([f["recall"][label] for f in folds]) for label in LABELS},
        "folds beating the baseline": sum(f["gain"] > 0 for f in folds),
    }


if __name__ == "__main__":
    print(json.dumps(summarise(run(development_rows(load()))), indent=2))
