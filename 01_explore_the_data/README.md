# Step 1: Explore the data

**Question:** what is in this dataset, and what could mislead a model?

```bash
python 01_explore_the_data/explore.py
```

| | |
|---|---|
| Questions | 1,000 |
| Answers | 552 yes, 338 no, 110 maybe |
| Missing or duplicate questions | 0 |
| Abstract length | 49 to 398 words, median 200.5 |

**What it shows:** always answering "yes" scores 55.2%. Any model has to beat that before its accuracy means anything. "Maybe" is rare, so accuracy alone could hide a model that never predicts it.

**Next:** Step 2 tries to find the right abstract for each question.
