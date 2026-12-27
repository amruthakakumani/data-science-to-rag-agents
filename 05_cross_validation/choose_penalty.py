"""Step 5, Part B: choose a setting by cross-validation, then test it once."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cross_validate import LABELS, development_rows, load, rarity, splits, to_matrix, train

PENALTIES = [0.0001, 0.001, 0.01, 0.1]

# Step 4 takes 300 steps of size 5. With the two strongest penalties that is too
# big a step: the model jumps between "always yes" and "always no" and never
# settles. Smaller steps, and more of them, let every penalty finish training.
RATE, STEPS = 2.5, 3000


def prepare(texts, training, test):
    """Word vectors for both parts, using word rarities from the training part only."""
    idf = rarity([texts[i] for i in training])
    return (to_matrix([texts[i] for i in part], idf) for part in (training, test))


def compact(x_train, x_test):
    """Describe the same vectors with fewer columns, so that training is faster.

    There are about 11,000 words but only 640 training texts, so 640 columns can
    hold every distance and angle between them. Predictions stay the same.
    """
    directions, _ = np.linalg.qr(x_train.T)
    return x_train @ directions, x_test @ directions


def accuracy(model, x, y):
    weights, bias = model
    return float(((x @ weights + bias).argmax(axis=1) == y).mean())


def score_shuffle(job):
    """For each fold: the baseline, then training and test accuracy per penalty."""
    texts, y, k, seed, penalties = job
    folds = []
    for training, test in splits(y, k, seed):
        x_train, x_test = compact(*prepare(texts, training, test))
        scores = []
        for penalty in penalties:
            model = train(x_train, y[training], STEPS, RATE, penalty)
            scores.append([accuracy(model, x_train, y[training]), accuracy(model, x_test, y[test])])
        baseline = (y[test] == np.bincount(y[training]).argmax()).mean()
        folds.append((float(baseline), scores))
    return folds


def cross_validate(texts, y, k=5, shuffles=10, penalties=PENALTIES):
    """One row per penalty, averaged over every fold of every shuffle."""
    with ProcessPoolExecutor() as pool:
        jobs = [(texts, y, k, seed, penalties) for seed in range(shuffles)]
        folds = [fold for part in pool.map(score_shuffle, jobs) for fold in part]
    baseline = np.array([b for b, _ in folds])
    scores = np.array([s for _, s in folds])
    return [
        {
            "penalty": penalty,
            "training accuracy": float(scores[:, i, 0].mean()),
            "accuracy": float(scores[:, i, 1].mean()),
            "gain": float((scores[:, i, 1] - baseline).mean()),
        }
        for i, penalty in enumerate(penalties)
    ]


def choose(table):
    """Best average accuracy. A tie goes to the stronger penalty, the simpler model."""
    return max(table, key=lambda row: (round(row["accuracy"], 9), row["penalty"]))["penalty"]


def final_test(rows, penalty, n_test=200, seed=0):
    """Train on all 800 development questions and score Step 4's 200, once."""
    order = np.random.default_rng(seed).permutation(len(rows))
    test, training = order[:n_test], order[n_test:]
    texts, y = texts_and_answers(rows)
    x_train, x_test = compact(*prepare(texts, training, test))
    model = train(x_train, y[training], STEPS, RATE, penalty)
    predicted = (x_test @ model[0] + model[1]).argmax(axis=1)
    return {
        "accuracy": float((predicted == y[test]).mean()),
        "baseline": float((y[test] == np.bincount(y[training]).argmax()).mean()),
        "predictions": {label: int((predicted == i).sum()) for i, label in enumerate(LABELS)},
    }


def texts_and_answers(rows):
    texts = [r["question"] + " " + r["abstract"] for r in rows]
    return texts, np.array([LABELS.index(r["answer"]) for r in rows])


if __name__ == "__main__":
    data = load()
    results = cross_validate(*texts_and_answers(development_rows(data)))
    chosen = choose(results)
    print(json.dumps({"cross-validation": results, "chosen": chosen}, indent=2))
    if "--final-test" in sys.argv:
        print(json.dumps({"final test": final_test(data, chosen)}, indent=2))
