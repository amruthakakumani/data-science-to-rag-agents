# Step 2: Keyword search

**Question:** how far does counting shared words get us?

```bash
python 02_keyword_search/search.py
```

| Recall@1 | Recall@5 |
|---|---|
| 0.884 | 0.947 |

Recall@1 is how often the right abstract comes first. Recall@5 is how often it is in the top five.

**What it shows:** a very simple method already does well, partly because each question was written from its abstract and reuses its words.

**Weakness:** "the" counts as much as "mitochondria", and longer abstracts have more chances to match.

**Next:** Step 3 makes rare words count for more, using TF-IDF.
