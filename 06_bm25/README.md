# Step 6: BM25 search

**Status: in progress.** This plan was written before running BM25 in this project. Results will be added below it, and anything decided later will be labelled exploratory.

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

**Known limits, stated in advance**

- The [finished version](https://github.com/amruthakakumani/pubmed-evidence-agent) of this path already reports 0.947 for BM25 on these questions. It splits abstracts into sections and drops common words, which this step does not, so the numbers may differ. The expectations above were still written knowing it.
- Each question was written from its own abstract, which makes keyword search look better than it would on real questions.
- With 500 questions in each half, 1 point is only 5 questions. Whether a gap that small is luck is a question for Step 7.
