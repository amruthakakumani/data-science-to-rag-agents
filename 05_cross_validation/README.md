# Step 5: Cross-validation

**Status: in progress.** Part A is done, Part B is not. The plan was written before running the experiment, and the results are below it. Anything decided later will be labelled exploratory.

**Question:** Step 4 scored 54.5% on one random set of 200 questions. How much of that was luck of the draw?

**Why it matters:** if a score moves several points when only the split changes, a team could pick the wrong model because of one lucky split.

## The idea

Cut the questions into 5 equal parts, called folds. Train on 4, test on the fifth, and repeat until every question has been tested exactly once. The scores then show both a typical result and how much it moves.

## Plan

| | |
|---|---|
| **Data** | The 800 questions Step 4 trained on. Its 200 test questions stay out until the end |
| **Model** | Step 4's logistic regression, unchanged |
| **Baseline** | Always answering the most common training answer |
| **Main measure** | Accuracy, minus the baseline's accuracy on the same fold |
| **Second measure** | Recall for each answer, because Step 4 never predicted "maybe" |
| **Procedure** | 5 folds, repeated with 10 different shuffles, keeping the same share of yes, no and maybe in every fold |
| **Leakage check** | Word rarities are worked out again from each fold's training questions only |

**Part A, luck of the draw.** Report the average, lowest and highest score over the 50 folds.
*Expectation:* the best and worst folds differ by at least 5 percentage points.

**Part B, choosing a setting.** Compare four strengths of the penalty that discourages memorising (0.0001, 0.001, 0.01 and 0.1), choose the one with the best average score, then test it once on the 200 held-back questions.
*Expectation:* the chosen setting beats the baseline by less than 3 points, because word counts say what a study is about, not what it found.

**Known limits, stated in advance**

- The 200 questions were already scored once in Step 4, so they are not completely fresh.
- Scores from repeated folds share training data, so they are not independent. Their spread describes how much results move; it is not a confidence interval. Step 7 covers those.

## Results, Part A: luck of the draw

```bash
python 05_cross_validation/cross_validate.py   # about 1 to 2 minutes on 4 cores
```

| Over 50 folds of 160 questions | Average | Lowest | Highest |
|---|---|---|---|
| Classifier accuracy | 56.2% | 52.5% | 59.4% |
| Always answering "yes" | 55.9% | 55.6% | 56.2% |
| **Classifier minus baseline** | **+0.3 points** | −3.1 | +3.7 |

| Recall for each answer | Average | Lowest | Highest |
|---|---|---|---|
| yes | 96.3% | 93.3% | 100% |
| no | 7.0% | 0% | 14.5% |
| maybe | 0% | 0% | 0% |

**What it shows**

- **The expectation held.** The best and worst folds differ by 6.9 points, more than the 5 predicted, though the model and its settings never changed.
- **Step 4's small lead looks like luck.** It beat the baseline by 2.0 points on its one split. Here the average lead is 0.3 points, and the classifier wins in only 24 of 50 folds.
- **It has learned to say "yes".** It finds 7% of the "no" answers and never finds a "maybe".

**Weakness:** the spread describes how much results move. It is not a confidence interval, because the folds share training data.

**Next:** Part B tries four penalty strengths, to see if the weak score comes from memorising or from the words themselves.
