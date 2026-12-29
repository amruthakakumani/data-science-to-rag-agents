# Step 6: BM25 search

**Status: in progress.** Part A is done, and Part B comes next. The plan below was written before running BM25 in this project.

**Question:** Step 3 found that counting repeated words hurts search. Does it still hurt if each extra repeat counts for less?

**Why it matters:** BM25 is a standard first choice for keyword search, and many AI question-answering systems use it to find their sources. If a team cannot beat it, a more complex search may not be worth its cost.

## The idea

BM25 scores each word that the question and an abstract share, then adds the scores up. It has three parts:

1. **Rarity**, as in Step 3: rare words count for more.
2. **Repeats that level off.** The second mention of a word adds less than the first, and the tenth adds almost nothing. The setting `k1` controls how quickly this happens. At 0, repeats are ignored.
3. **Length.** A long abstract mentions more words by chance, so its repeats count for less. The setting `b` controls how much, from 0 (not at all) to 1 (fully).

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
- **The lead over the best mix is small.** It comes from 30 questions won and 15 lost. BM25 is not better on every question, and Step 7 will check whether a gap like this could be luck.
