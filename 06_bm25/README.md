# Step 6: BM25 search

**Answer:** no. Once extra repeats count for less, search gets better: the right abstract comes first 95.2% of the time, against 86.5% for TF-IDF. Tuning BM25's settings on these questions did not help, so the usual ones are kept.

The plan below was written before running BM25 in this project.

**Question:** Step 3 found that counting repeated words hurts search. Does it still hurt if each extra repeat counts for less?

**Why it matters:** BM25 is a standard first choice for keyword search, and many AI question-answering systems use it to find their sources. If a team cannot beat it, a more complex search may not be worth its cost.

## The idea

BM25 scores each word that the question and an abstract share, then adds the scores up. It has three parts:

1. **Rarity**, as in Step 3: rare words count for more.
2. **Repeats that level off.** The second mention of a word adds less than the first, and the tenth adds almost nothing. The setting `k1` controls how quickly this happens. At 0, repeats are ignored.
3. **Length.** A long abstract mentions more words by chance, so its repeats count for less. The setting `b` controls how much, from 0 (not at all) to 1 (fully).

The formula comes from Robertson, Walker, Jones, Hancock-Beaulieu and Gatford, [Okapi at TREC-3](https://www.microsoft.com/en-us/research/publication/okapi-at-trec-3) (1994). They already used values of `b` around 0.75. The rarity formula here is a common later version that never goes below zero.

## Plan

| | |
|---|---|
| **Data** | The same 1,000 questions and abstracts as Steps 2 and 3 |
| **Main measure** | Recall@1: how often the right abstract comes first |
| **Second measure** | Recall@5 |
| **Compared with** | Step 2 (0.884), Step 3's TF-IDF (0.865) and Step 3's best mix, rarity with length (0.937) |
| **Also counted** | How many questions each method gets right that the other gets wrong |

**Part A, usual settings.** Run BM25 once with the commonly used `k1 = 1.5` and `b = 0.75`.
*Expectation:* it beats TF-IDF, and finishes within 2 points of Step 3's best mix.

**Part B, what each setting does.** Following Step 5, choose on one half of the questions and check on the other half. Try every pair of `k1` in 0, 0.5, 1.5, 3 and 10 with `b` in 0, 0.25, 0.5, 0.75 and 1. Take the pair with the best recall@1 on the first 500 questions, then score it once on the other 500, next to the usual settings.
*Expectation:* the chosen pair beats the usual settings by less than 1 point on the second half.

*Added on 29 December, after Part A and before running Part B:* if several pairs tie, take the one closest to the usual settings, counted in steps along the two lists. The code is in [choose_settings.py](choose_settings.py).

**Known limits, stated in advance**

- The [finished version](https://github.com/amruthakakumani/pubmed-evidence-agent) of this path already reports 0.947 for BM25 on these questions. It splits abstracts into sections and drops common words, which this step does not, so the numbers may differ. The expectations above were still written knowing it.
- Each question was written from its own abstract, which makes keyword search look better than it would on real questions.
- With 500 questions in each half, 1 point is only 5 questions. Whether a gap that small is luck is a question for Step 7.

## Part A results: the usual settings

```bash
python 06_bm25/compare.py   # about 10 seconds
```

| Search | Recall@1 | Recall@5 | Only BM25 right | Only this one right |
|---|---|---|---|---|
| **BM25** | **0.952** | **0.983** | | |
| Step 2: count shared words | 0.884 | 0.947 | 79 | 11 |
| Step 3: TF-IDF | 0.865 | 0.972 | 93 | 6 |
| Step 3: best mix (rarity and length, no repeats) | 0.937 | 0.974 | 30 | 15 |

"Right" means the question's own abstract came first. The last two columns count questions where one search was right and the other was not.

**The expectation held.** BM25 beat TF-IDF by 8.7 points and finished within 2 points of Step 3's best mix, 1.5 points above it.

**What it shows**

- **Repeats can be used without the harm seen in Step 3.** TF-IDF counts every repeat in full and scored 0.865. BM25 also counts repeats, but lets them level off, and scored 0.952.
- **It does not yet show that levelling off is the reason.** BM25 also handles length and rarity differently from TF-IDF. Part B changes the settings one at a time to look at this.
- **The lead over the best mix is small.** It comes from 30 questions won and 15 lost. BM25 is not better on every question, and [Step 7](../07_confidence) found that a gap like this could be luck.

## Part B results: choosing the settings

```bash
python 06_bm25/choose_settings.py   # a few seconds
```

Recall@1 on the first 500 questions:

| k1 | b = 0 | b = 0.25 | b = 0.5 | b = 0.75 | b = 1 |
|---|---|---|---|---|---|
| 0 (ignore repeats) | 0.936 | 0.936 | 0.936 | 0.936 | 0.936 |
| 0.5 | 0.940 | 0.940 | **0.942** | 0.940 | 0.942 |
| 1.5 | 0.928 | 0.930 | 0.932 | 0.938 (usual) | 0.936 |
| 3 | 0.916 | 0.924 | 0.928 | 0.930 | 0.934 |
| 10 (repeats barely level off) | 0.882 | 0.888 | 0.888 | 0.892 | 0.880 |

Two pairs tied for first. The tie rule took `k1 = 0.5` with `b = 0.5`, which is nearer the usual settings.

Then both were scored once on the other 500 questions:

| Settings | Recall@1 on the second half |
|---|---|
| Chosen: k1 = 0.5, b = 0.5 | 0.954 |
| **Usual: k1 = 1.5, b = 0.75** | **0.966** |

**The expectation was wrong.** The chosen pair was expected to win by less than 1 point. It lost by 1.2 points: 2 questions won and 8 lost.

**What it shows**

- **The best score on the questions used for choosing was partly luck.** The chosen pair led by 0.4 points there, which is 2 questions out of 500, and the lead did not carry over.
- **Repeats have to level off.** With `k1 = 10` they barely do, and recall@1 drops to about 0.89 at every `b`. This is the harm Step 3 found.
- **Once they level off, counting them adds little.** Ignoring repeats completely scores 0.936, and the best setting scores 0.942. On these questions, most of the benefit comes from not over-counting repeats, not from counting them.
- **Length matters most when repeats count a lot.** With `k1 = 3`, going from `b = 0` to `b = 1` adds 1.8 points. With `k1 = 0.5` it adds 0.2.

## Was the split just unlucky? (exploratory)

```bash
python 06_bm25/many_splits.py   # a few seconds
```

Decided after seeing Part B, so this is a check and not part of the plan. It repeats Part B on 1,000 random halves of the same questions.

| Chosen pair minus usual pair | Average |
|---|---|
| On the half used for choosing | +0.21 points |
| On the other half | **−0.25 points** |

- **Part B's split was on the unlucky side, but its direction was typical.** A loss of 1.2 points or more came up in 96 of the 1,000 splits.
- **Tuning never paid off.** On the other half, the chosen pair was the same as the usual one or tied with it 631 times, worse 369 times, and better 0 times.
- **The usual settings are already close to the best here.** On all 1,000 questions they score 0.952. The best of the 25 pairs scores 0.953, which is 1 question more.

The 1,000 splits reuse the same 1,000 questions, so they are not 1,000 separate experiments. They show how much the split matters, not how BM25 would do on new data.

## Weakness

- BM25 only matches exact words. If the question says "heart attack" and the abstract says "myocardial infarction", it finds nothing in common.
- Every question was written from its own abstract, so they share words. Real questions would be harder.
- Several gaps here are only a few questions wide. Nothing in this step says which of them could be luck.

## Next

Step 7 introduces confidence intervals and significance tests, and goes back over Steps 2 to 6 to see which differences hold up.
