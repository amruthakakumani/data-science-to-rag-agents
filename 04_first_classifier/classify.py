"""Step 4: predict yes/no/maybe with logistic regression, trained by gradient descent."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parents[1] / "03_tfidf_search"))
from search import rarity, vector

from get_data import load

LABELS = ["yes", "no", "maybe"]


def to_matrix(texts, idf):
    column = {w: i for i, w in enumerate(idf)}
    x = np.zeros((len(texts), len(idf)))
    for row, text in enumerate(texts):
        for word, value in vector(text, idf).items():
            x[row, column[word]] = value
    return x


def softmax(scores):
    """Turn any scores into probabilities that add up to 1."""
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


def train(x, y, steps=300, rate=5.0, penalty=1e-3):
    """Repeatedly nudge the weights in the direction that reduces the error."""
    target = np.eye(len(LABELS))[y]
    weights, bias = np.zeros((x.shape[1], len(LABELS))), np.zeros(len(LABELS))
    for _ in range(steps):
        error = softmax(x @ weights + bias) - target
        weights -= rate * (x.T @ error / len(x) + penalty * weights)
        bias -= rate * error.mean(axis=0)
    return weights, bias


def predict(rows, n_test=200, seed=0):
    """Train on one part. Return true and predicted answers for both parts, training first."""
    order = np.random.default_rng(seed).permutation(len(rows))
    test, training = order[:n_test], order[n_test:]
    texts = [r["question"] + " " + r["abstract"] for r in rows]
    y = np.array([LABELS.index(r["answer"]) for r in rows])

    # Word rarities come from the training texts only, so the test set stays unseen.
    idf = rarity([texts[i] for i in training])
    x_train, x_test = (to_matrix([texts[i] for i in part], idf) for part in (training, test))
    weights, bias = train(x_train, y[training])
    predicted = (x_test @ weights + bias).argmax(axis=1)
    refit = (x_train @ weights + bias).argmax(axis=1)
    return y[training], refit, y[test], predicted


def run(rows, n_test=200, seed=0):
    training, refit, test, predicted = predict(rows, n_test, seed)
    most_common = Counter(training.tolist()).most_common(1)[0][0]
    return {
        "training accuracy": float((refit == training).mean()),
        "test accuracy": float((predicted == test).mean()),
        "always-yes accuracy": float((test == most_common).mean()),
        "test predictions": {label: int((predicted == i).sum()) for i, label in enumerate(LABELS)},
        "test answers": {label: int((test == i).sum()) for i, label in enumerate(LABELS)},
    }


if __name__ == "__main__":
    for name, value in run(load()).items():
        print(f"{name:20} {value}")
