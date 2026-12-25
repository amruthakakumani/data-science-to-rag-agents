# Step 5: Cross-validation

**Status: in progress.** This plan was written before running the experiment. Results will be added below it, and anything decided later will be labelled exploratory.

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
