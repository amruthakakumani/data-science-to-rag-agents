# RAG from First Principles: Statistics, Search and Agents on Medical Questions

Two tracks, built up one small step at a time from plain Python to an AI agent. Every step uses the same 1,000 medical research questions, so each result can be compared with the one before.

**Who it is for:** anyone deciding whether a complex search or AI method is worth its cost over a simple one.

| Step | Data science | RAG and agents | Result |
|---|---|---|---|
| 1 | [Explore the data](01_explore_the_data) | | "Always yes" scores 55.2% |
| 2 | | [Keyword search](02_keyword_search) | Right abstract first 88.4% of the time |
| 3 | | [TF-IDF search from scratch](03_tfidf_search) | Rare-word weighting helps, counting repeats hurts |
| 4 | [First answer classifier](04_first_classifier) | | 54.5% on new questions, barely above "always yes" (52.5%) |
| 5 | [Cross-validation](05_cross_validation) | | Over 50 splits, even the best setting beats "always yes" by only 0.2 points |
| 6 | | [BM25 search from scratch](06_bm25) | Right abstract first 95.2% of the time, the best so far. Tuning its settings did not help |
| 7 | [Confidence intervals and significance tests](07_confidence) | | One gap in five is clearly real: the best TF-IDF mix beats word counting. BM25's further 1.5 points could still be luck |
| 8 | | Splitting documents into chunks | |
| 9 | | Embeddings and vector search | |
| 10 | Error analysis: where and why models fail | | |
| 11 | | First RAG pipeline: retrieve, then answer | |
| 12 | | First agent: a model that chooses its own tools | |
| 13 | Evaluating an agent against the baselines | | |

Steps without a link are not built yet. The finished version of this path is [pubmed-evidence-agent](https://github.com/amruthakakumani/pubmed-evidence-agent).

## Run it

Steps 1 to 3 need only Python 3.10 or later. Step 4 adds NumPy. The data downloads on first use.

```bash
python 01_explore_the_data/explore.py
python 02_keyword_search/search.py
python 03_tfidf_search/search.py
pip install -r requirements.txt
python 04_first_classifier/classify.py
python 06_bm25/compare.py
python 06_bm25/choose_settings.py
python 07_confidence/earlier_scores.py
python 07_confidence/five_tests.py
pytest
```

Data: PubMedQA (Jin et al., 2019), MIT licence.
