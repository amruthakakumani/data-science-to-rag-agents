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
