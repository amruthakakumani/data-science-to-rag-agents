"""Step 6: BM25 search from scratch. Rare words count more, and repeats level off."""

import math
import re
from collections import Counter


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rarity(total, containing):
    """Like Step 3's rarity, but never zero, even for a word found in every document."""
    return math.log(1 + (total - containing + 0.5) / (containing + 0.5))


def repeats(count, length, average_length, k1, b):
    """How much `count` mentions of a word are worth in a document of this length.

    One mention in a document of average length is worth 1. More mentions add
    less and less, and the total never goes above k1 + 1.
    """
    size = 1 - b + b * length / average_length
    return count * (k1 + 1) / (count + k1 * size)


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        counts = [Counter(words(d)) for d in documents]
        lengths = [sum(c.values()) for c in counts]
        average = sum(lengths) / len(lengths)
        containing = Counter(w for c in counts for w in c)

        # For each word, list the documents that use it and what it is worth there.
        # A search then only looks at documents that share a word with the question.
        self.size = len(documents)
        self.index = {}
        for i, (count, length) in enumerate(zip(counts, lengths)):
            for word, n in count.items():
                worth = rarity(self.size, containing[word]) * repeats(n, length, average, k1, b)
                self.index.setdefault(word, []).append((i, worth))

    def scores(self, question):
        totals = [0.0] * self.size
        for word in set(words(question)):
            for i, worth in self.index.get(word, []):
                totals[i] += worth
        return totals

    def rank(self, question):
        """Document positions, best first. Ties keep their original order."""
        totals = self.scores(question)
        return sorted(range(self.size), key=lambda i: -totals[i])
