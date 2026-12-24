import importlib.util
from pathlib import Path


def step(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, Path(__file__).parent / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_counts_answers_and_duplicates():
    row = {"question": "q", "abstract": "one two", "answer": "yes"}
    result = step("01_explore_the_data/explore.py").summarise([row, row])
    assert result["answers"] == [("yes", 2)]
    assert result["duplicate_questions"] == 1
    assert result["words_mean"] == 2


def test_search_ranks_by_shared_words():
    search = step("02_keyword_search/search.py")
    documents = ["cats and dogs", "aspirin and stroke risk"]
    assert search.rank("Does aspirin lower stroke risk?", documents) == [1, 0]
    assert search.recall_at(1, ["dogs", "aspirin"], documents) == 1


def test_tfidf_ignores_words_found_everywhere():
    tfidf = step("03_tfidf_search/search.py")
    documents = ["the cat", "the dog"]
    idf = tfidf.rarity(documents)
    assert idf["the"] == 0 and idf["cat"] > 0
    assert tfidf.similarity(tfidf.vector("the cat", idf), tfidf.vector("cat", idf)) == 1
    assert tfidf.recall(["the dog", "the cat"], documents, ks=(1, 2)) == {1: 0, 2: 1}
