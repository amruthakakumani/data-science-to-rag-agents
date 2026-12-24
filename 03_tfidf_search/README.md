# Step 3: TF-IDF search

**Question:** does search improve if rare words count for more than common ones?

```bash
python 03_tfidf_search/search.py
python 03_tfidf_search/why.py      # switches each part on one at a time
```

| Method | Recall@1 | Recall@5 |
|---|---|---|
| Step 2: count shared words | **0.884** | 0.947 |
| Step 3: TF-IDF | 0.865 | **0.972** |

The right abstract reaches the top five more often, but comes first slightly *less* often. TF-IDF combines three ideas, so `why.py` tests them separately:

| Rare words count more | Repeated words count more | Adjust for length | Recall@1 | Recall@5 |
|---|---|---|---|---|
| | | | 0.884 | 0.947 |
| ✓ | | | 0.933 | 0.975 |
| ✓ | | ✓ | **0.937** | 0.974 |
| ✓ | ✓ | | 0.822 | 0.963 |
| ✓ | ✓ | ✓ | 0.871 | 0.971 |

(The last row differs slightly from the first table because here a word repeated in the question counts once.)

**What it shows:** weighting rare words helps a lot. Counting every repeat hurts, because an abstract that says one matching word ten times can beat one that matches several different words.

**Next:** Step 6 (BM25) keeps the rarity idea and limits how much repeats can add. First, Step 4 starts on the data science side.
