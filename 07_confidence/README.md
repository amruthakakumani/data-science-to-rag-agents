# Step 7: Could it be luck?

**Answer:** of five gaps tested, one is clearly real. Step 3's best mix beats counting shared words by 5.3 points. BM25's 1.5-point lead over that mix could still be luck once the other four tests are taken into account.

The plan below was written before any interval or test was worked out in this project, except for two dated additions.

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

*Added on 1 January, before the test was written or run:* check the coin-flip test the way Part A checked the interval, on made-up comparisons where the truth is known. Two methods disagree on 5% of questions, close to the 4.5% for BM25 and the best mix. Their true gap is 0, 1.5 or 3 points, with 200, 500, 1,000 or 5,000 questions and 2,000 made-up comparisons of each kind. Count how often the p-value falls below 0.05.
*Expectations:* with no true gap, at most 5% of comparisons (up to 6% allows for the luck of 2,000 tries), and well under 5% with 200 questions, because about 10 coins cannot give a result of exactly 5%. With a true gap of 1.5 points and 1,000 questions, about half are noticed (40% to 60%). With 200 questions, fewer than 1 in 5.

**Part C, five tests at once**

With five tests, the chance that at least one looks real by luck alone is higher than with one. Part C measures that and corrects for it.

*Added on 2 January, before Part C was run:* two ways to correct are compared.

- **Divide the limit:** with five tests, ask for p below 0.05 / 5 = 0.01 in each. This is the Bonferroni correction.
- **Holm's method:** sort the p-values. The smallest must be below 0.05 / 5, the next below 0.05 / 4, and so on, stopping at the first that fails. It gives the same protection and never notices fewer real gaps.

Make up 10,000 rounds of five comparisons. In each, the number of questions where the two methods differ is the real one from Part B (157, 89, 45, 10 and 12).
1. *If no gap is real:* how often does at least one of the five look real? *Expectation:* between 12% and 22% without a correction. It would be 23% if each test were wrong exactly 1 time in 20, but coin counts make each one a little stricter. With either correction, at most 5%.
2. *If only the best mix and BM25 are truly better, by the gaps measured in Part B:* how often is BM25's gap noticed? *Expectation:* about half the time without a correction and about a third with Holm's method.

Then apply both corrections to the five real p-values. Those are published above, so what happens to them can already be worked out by hand.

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

## Results, Part A: intervals for the earlier scores

```bash
python 07_confidence/earlier_scores.py   # about 25 seconds
```

| Search, 1,000 questions | Recall@1 (95% interval) | Recall@5 (95% interval) |
|---|---|---|
| Step 2: shared words | 0.884 (0.864 to 0.904) | 0.947 (0.932 to 0.961) |
| Step 3: TF-IDF | 0.865 (0.844 to 0.885) | 0.972 (0.961 to 0.982) |
| Step 3: best mix | 0.937 (0.921 to 0.951) | 0.974 (0.964 to 0.983) |
| Step 6: BM25 | 0.952 (0.938 to 0.965) | 0.983 (0.975 to 0.991) |

| Predicting the answer, 200 questions | Accuracy (95% interval) |
|---|---|
| Step 4: classifier | 0.545 (0.475 to 0.610) |
| Always answering "yes" | 0.525 (0.455 to 0.595) |

**The expectation held.** The search scores could move by about 1 to 2 points either way, and the classifier's by about 7.

**What it shows**

- **Step 4's test was too small for its question.** The classifier led by 2 points, but each score could move by 7. A real 2-point gain would be very hard to see with 200 questions.
- **More questions help slowly.** Five times as many questions makes an interval only about half as wide, because its width shrinks with the square root of the number of questions.
- **Overlapping intervals do not settle a comparison.** BM25's interval overlaps the best mix's, but both searches answered the same questions. A question that is hard for one is often hard for the other, so what counts is where they differ. Part B looks at that directly.

## Results, Part B: does the coin-flip test work?

```bash
python 07_confidence/check_coin_flips.py   # about a second
```

How often the test called a gap real (p below 0.05), over 2,000 made-up comparisons of each kind, where the two methods disagree on 5% of questions:

| True gap | 200 questions | 500 questions | 1,000 questions | 5,000 questions |
|---|---|---|---|---|
| None | 2.5% | 3.6% | 4.3% | 4.3% |
| 1.5 points | 7.8% | 25.1% | 52.1% | 99.9% |
| 3 points | 36.7% | 81.8% | 99.2% | 100.0% |

**The expectations held.**

- **It rarely raises a false alarm.** With no true gap, it called one real less than 5% of the time at every size.
- **It misses real gaps in small tests.** A true gap of 1.5 points is noticed about half the time with 1,000 questions, and 1 time in 13 with 200.
- **So "not significant" does not mean "no difference".** It can also mean there were too few questions to tell.

This is known as McNemar's test, from [Quinn McNemar's 1947 paper](https://doi.org/10.1007/BF02295996).

## Results, Part B: which gaps could be luck?

```bash
python 07_confidence/compare_steps.py   # about 10 seconds
```

| Comparison | Gap in points (95% interval) | Won | Lost | p-value |
|---|---|---|---|---|
| TF-IDF against shared words | −1.9 (−4.3 to +0.6) | 69 | 88 | 0.15 |
| **Best mix against shared words** | **+5.3 (+3.5 to +7.1)** | 71 | 18 | 0.00001 |
| BM25 against best mix | +1.5 (+0.3 to +2.8) | 30 | 15 | 0.035 |
| Tuned BM25 against usual BM25 | −1.2 (−2.6 to 0.0) | 2 | 8 | 0.11 |
| Classifier against always "yes" | +2.0 (−1.5 to +5.5) | 8 | 4 | 0.39 |

"Won" counts the questions only the first method got right, and "lost" those only the second did. The p-values are not yet corrected for running five tests. Part C does that.

**One expectation held and one was wrong.** The best mix beats shared words, as expected. But TF-IDF was expected to be clearly worse than shared words, and its interval includes zero.

**What it shows**

- **Only one gap is beyond doubt so far:** the best mix over shared words. Luck alone would give a gap that large about once in 100,000 tries or less.
- **BM25's lead is probably real, but not settled.** Luck would give a gap like 30 to 15 about 1 time in 28, and with five tests, one such result is not rare.
- **Step 3's TF-IDF may not be worse than plain word counting.** The two searches disagree on 157 questions, so a 19-question gap is within reach of luck.
- **The classifier has not been shown to beat always "yes".** It differs on 12 questions, which is too few to tell.
- **The size of the gap is not the whole story.** TF-IDF's 1.9 points could be luck, while BM25's 1.5 are harder to explain that way, because BM25 and the best mix disagree on far fewer questions.

## Results, Part C: five chances to be lucky

```bash
python 07_confidence/five_tests.py   # about 15 seconds
```

10,000 made-up rounds of five comparisons:

| | At least one false alarm, when no gap is real | BM25's gap noticed, when it is real |
|---|---|---|
| No correction | **16.0%** | 56.5% |
| Divide the limit (Bonferroni) | 2.8% | 31.4% |
| Holm's method | 2.8% | 31.6% |

**The expectations held.** Without a correction, about 1 round in 6 finds something that is not there. Either correction brings that well below 5%. The price is that a real gap like BM25's is noticed about a third of the time instead of a little over half.

The same corrections on the five real comparisons:

| Comparison | p-value | After Bonferroni | After Holm | Could it be luck? |
|---|---|---|---|---|
| **Best mix against shared words** | 0.00000001 | 0.00000006 | 0.00000006 | **No** |
| BM25 against best mix | 0.036 | 0.18 | 0.14 | Yes |
| Tuned BM25 against usual BM25 | 0.11 | 0.55 | 0.33 | Yes |
| TF-IDF against shared words | 0.15 | 0.75 | 0.33 | Yes |
| Classifier against always "yes" | 0.39 | 1.00 | 0.39 | Yes |

The p-values are counted exactly here, so they can differ slightly from Part B's coin flips (0.0357 against 0.0352 for BM25).

## What this step shows

- **One of the five gaps stands up:** the best mix really is better than counting shared words.
- **BM25's lead over the best mix does not.** Alone, it passed the usual test. As one of five, it is no longer convincing. That does not mean the two are equal: a test this strict would notice a real gap of that size only about a third of the time.
- **A correction is a trade.** Fewer false alarms means more real gaps missed. More questions is the only way to reduce both.
- **Which search to use is still a fair choice.** BM25 scored highest, so there is no reason to avoid it. What the evidence does not support is paying a lot to switch from the best mix.

## Weakness

- The made-up rounds treat the five comparisons as separate. The real ones share questions and searches. Both corrections still work in that case, but the 16% could be different.
- The comparisons were chosen after seeing the scores, so even the corrected p-values are a little too kind.
- BM25's much larger lead over plain TF-IDF (93 questions won, 6 lost) was not one of the five planned tests. It is more lopsided than the one gap that passed.
- Nothing here fixes the questions themselves. Each was written from its own abstract, so every score is higher than it would be on real questions.

Holm's method is from Sture Holm's 1979 paper, "A Simple Sequentially Rejective Multiple Test Procedure", in the Scandinavian Journal of Statistics.

## Next

Every search so far treats an abstract as one block of text. Step 8 splits the abstracts into smaller pieces and measures whether that helps. Its comparisons will use the intervals and tests from this step.
