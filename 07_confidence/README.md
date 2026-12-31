# Step 7: Could it be luck?

**Status: in progress.** This plan was written before any interval or test was worked out in this project.

**Question:** which of the differences found in Steps 2 to 6 are real, and which could be the luck of these particular questions?

**Why it matters:** BM25 beat the next best search by 1.5 points, which came down to 45 questions out of 1,000. A team that switches tools because of a lucky 1.5 points has paid for nothing.

## Two ideas

**1. A confidence interval says how far a score could move.** Our 1,000 questions are one sample of all the questions people might ask. Another 1,000 would give a slightly different score. We cannot collect them, but we can imitate it: draw 1,000 questions from ours at random, allowing repeats, and score those. Do this 5,000 times. The middle 95% of those scores is the interval. This is called the **bootstrap**.

**2. A significance test asks how surprising a gap would be if nothing were going on.** Suppose two searches were equally good. Then for each question where only one is right, it would be a coin flip which one. Flip those coins many times and count how often the gap is as large as the real one. That share is the **p-value**. A small one means luck is a poor explanation.

## Plan

**Part A, intervals for single scores**

First, check that the method works. Make up tests where the true score is known, and count how often the 95% interval contains it. It should be about 95 times in 100. Use true scores of 0.5 and 0.95, tests of 20, 200 and 1,000 questions, and 2,000 made-up tests of each kind.
*Expectation:* close to 95% (between 92% and 97%) with 200 or 1,000 questions, but below 80% with 20 questions and a true score of 0.95. In a test that small, most samples contain no misses or one, so the bootstrap cannot see how unsure it should be.

Then put an interval on every search score from Steps 2, 3 and 6, and on Step 4's classifier.
*Expectation:* about 1 to 2 points either way for the searches with 1,000 questions, and about 7 points either way for the classifier with 200.

**Part B, comparing two methods on the same questions**

| | Comparison | Questions |
|---|---|---|
| 1 | TF-IDF against shared words | 1,000 |
| 2 | Step 3's best mix against shared words | 1,000 |
| 3 | BM25 against Step 3's best mix | 1,000 |
| 4 | BM25 tuned against BM25 with its usual settings | the 500 it was not tuned on |
| 5 | Step 4's classifier against always answering "yes" | 200 |

For each: the difference with a 95% interval, and a p-value from the coin-flip test. The counts of wins and losses were already published for 3, 4 and 5, so there are no blind predictions for those.
*Expectation for 1 and 2:* TF-IDF is worse than shared words and the best mix is better, both with intervals that exclude zero.

**Part C, five tests at once**

With five tests, the chance that at least one looks real by luck alone is higher than with one. Part C measures that and corrects for it.

**Known limits, stated in advance**

- An interval only covers the luck of which questions were picked. It says nothing about the questions being unrealistically easy, which they are.
- These comparisons were chosen after seeing the scores from Steps 2 to 6, so a small p-value here is weaker evidence than it would be for a comparison chosen in advance.

## Results, Part A: does the interval work?

```bash
python 07_confidence/check_interval.py   # a few seconds
```

How often the 95% interval held the true score, over 2,000 made-up tests of each kind:

| True score | 20 questions | 200 questions | 1,000 questions |
|---|---|---|---|
| 0.5 | 95.2% | 96.0% | 96.0% |
| 0.95 | **63.7%** | 95.8% | 94.8% |

**The expectation held.** With 200 or more questions the interval does what it says. With 20 questions and a true score of 0.95, it is wrong more than a third of the time.

**Why it fails there:** more than a third of such small tests contain no wrong answers at all. Drawing again from a list of right answers only gives right answers, so the interval says "exactly 100%". The bootstrap can only imitate variety that is already in the sample.

**What to take from it:** a near-perfect score on a handful of examples proves very little, even with an interval attached.
