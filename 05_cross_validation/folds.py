"""Step 5: split questions into folds that all have the same mix of answers."""

import numpy as np


def make_folds(labels, k, seed):
    """Give every item a fold number from 0 to k - 1.

    Each answer is shuffled and dealt out like cards, so rare answers such as
    "maybe" reach every fold. The deal carries on from one answer to the next,
    which keeps the fold sizes within one of each other.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    fold = np.empty(len(labels), dtype=int)
    dealt = 0
    for answer in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == answer))
        fold[members] = (dealt + np.arange(len(members))) % k
        dealt += len(members)
    return fold


def splits(labels, k, seed):
    """Yield (training positions, test positions), testing each fold once."""
    fold = make_folds(labels, k, seed)
    for i in range(k):
        yield np.flatnonzero(fold != i), np.flatnonzero(fold == i)
