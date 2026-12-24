# Step 4: A first classifier

**Question:** can a simple model predict the answer (yes, no or maybe) from the words in the question and abstract?

```bash
python 04_first_classifier/classify.py
```

The model is logistic regression on the TF-IDF vectors from Step 3, trained by gradient descent in NumPy on 800 questions and tested on the other 200.

| | Accuracy |
|---|---|
| On the questions it trained on | 0.878 |
| On 200 new questions | **0.545** |
| Always answering "yes" on those 200 | 0.525 |

**What it shows:** the model mostly memorised its training questions. On new ones it beats "always yes" by 4 questions out of 200, too few to call a real improvement. It answered "yes" 186 times and never answered "maybe", though 28 answers were "maybe".

**Why it is hard:** the words say what a study is about, not what it found.

**Weakness of this test:** it is a single split. Another random 200 could give a different score.

**Next:** Step 5 uses cross-validation to see how much the score moves.
