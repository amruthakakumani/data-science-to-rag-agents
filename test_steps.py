import importlib.util
import sys
from pathlib import Path

import numpy as np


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


def test_classifier_learns_an_easy_pattern():
    classifier = step("04_first_classifier/classify.py")
    texts = {"yes": "improved strongly", "no": "failed badly", "maybe": "unclear mixed"}
    rows = [
        {"question": "q", "abstract": texts[label], "answer": label}
        for label in classifier.LABELS * 20
    ]
    assert classifier.run(rows, n_test=15)["test accuracy"] == 1


def test_softmax_gives_probabilities_even_for_huge_scores():
    p = step("04_first_classifier/classify.py").softmax(np.array([[1000.0, 0.0]]))
    assert np.allclose(p, [[1, 0]])


def test_folds_test_every_item_once_and_never_train_on_it():
    labels = ["yes"] * 55 + ["no"] * 34 + ["maybe"] * 12
    tested = []
    for training, test in step("05_cross_validation/folds.py").splits(labels, k=5, seed=1):
        assert not set(training) & set(test)
        assert len(training) + len(test) == len(labels)
        tested += test.tolist()
    assert sorted(tested) == list(range(len(labels)))


def test_folds_have_equal_sizes_and_the_same_answer_mix():
    labels = np.array(["yes"] * 55 + ["no"] * 34 + ["maybe"] * 12)
    fold = step("05_cross_validation/folds.py").make_folds(labels, k=5, seed=1)
    for group in [fold, *(fold[labels == answer] for answer in ("yes", "no", "maybe"))]:
        sizes = np.bincount(group, minlength=5)
        assert sizes.max() - sizes.min() <= 1


def test_folds_change_with_the_seed_and_repeat_for_the_same_seed():
    make_folds = step("05_cross_validation/folds.py").make_folds
    labels = ["yes", "no"] * 50
    assert (make_folds(labels, 5, seed=1) == make_folds(labels, 5, seed=1)).all()
    assert (make_folds(labels, 5, seed=1) != make_folds(labels, 5, seed=2)).any()


def test_step_4_test_questions_stay_out_of_cross_validation():
    rows = list(range(1000))
    order = np.random.default_rng(0).permutation(1000)  # the split Step 4 makes
    kept = step("05_cross_validation/cross_validate.py").development_rows(rows)
    assert len(kept) == 800
    assert not set(kept) & set(order[:200].tolist())


def test_fold_scores_use_training_texts_only_and_match_a_hand_count(monkeypatch):
    cross_validate = step("05_cross_validation/cross_validate.py")
    seen = []
    rarity = cross_validate.rarity
    monkeypatch.setattr(cross_validate, "rarity", lambda texts: seen.extend(texts) or rarity(texts))
    words = {"yes": "improved strongly", "no": "failed badly", "maybe": "unclear mixed"}
    answers = ["yes", "yes", "no", "maybe"] * 6
    texts = [f"{words[a]} study{i}" for i, a in enumerate(answers)]
    y = np.array([cross_validate.LABELS.index(a) for a in answers])
    result = cross_validate.score_fold(texts, y, np.arange(16), np.arange(16, 24))
    assert seen == texts[:16]
    assert result["accuracy"] == 1 and result["baseline"] == 0.5 and result["gain"] == 0.5
    assert result["recall"] == {"yes": 1, "no": 1, "maybe": 1}


def test_compact_vectors_give_the_same_predictions():
    part_b = step("05_cross_validation/choose_penalty.py")
    rng = np.random.default_rng(0)
    x_train, x_test, y = rng.random((30, 200)), rng.random((10, 200)), np.arange(30) % 3
    small_train, small_test = part_b.compact(x_train, x_test)
    assert small_train.shape == (30, 30)
    full, small = (part_b.train(x, y, steps=50, rate=0.1) for x in (x_train, small_train))
    assert np.allclose(x_test @ full[0] + full[1], small_test @ small[0] + small[1])


def test_choice_is_the_best_average_and_ties_go_to_the_stronger_penalty():
    choose = step("05_cross_validation/choose_penalty.py").choose
    rows = [{"penalty": p, "accuracy": a} for p, a in [(0.01, 0.6), (0.1, 0.6), (1, 0.5)]]
    assert choose(rows) == 0.1


def test_final_test_scores_only_the_questions_step_4_held_back(monkeypatch):
    part_b = step("05_cross_validation/choose_penalty.py")
    words = {"yes": "improved strongly", "no": "failed badly", "maybe": "unclear mixed"}
    rows = [
        {"question": f"q{i}", "abstract": words[a], "answer": a}
        for i, a in enumerate(["yes", "yes", "no", "maybe"] * 10)
    ]
    held_back = np.random.default_rng(0).permutation(40)[:10]
    seen = []
    prepare = part_b.prepare
    monkeypatch.setattr(
        part_b, "prepare", lambda t, train, test: seen.append(test) or prepare(t, train, test)
    )
    result = part_b.final_test(rows, penalty=0.001, n_test=10)
    assert len(seen) == 1 and seen[0].tolist() == held_back.tolist()
    assert result["accuracy"] == 1
    assert sum(result["predictions"].values()) == 10


def test_training_settles_even_with_the_strongest_penalty():
    """Held back this hard, a model should fall back to the most common answer."""
    part_b = step("05_cross_validation/choose_penalty.py")
    y = np.repeat([0, 1, 2], [55, 34, 11])
    x = np.random.default_rng(0).random((100, 20))
    x /= np.linalg.norm(x, axis=1, keepdims=True)  # length 1, like the word vectors
    models = [part_b.train(x, y, steps, part_b.RATE, 0.1) for steps in (part_b.STEPS, part_b.STEPS + 1)]
    assert np.allclose(models[0][0], models[1][0]) and np.allclose(models[0][1], models[1][1])
    assert ((x @ models[0][0] + models[0][1]).argmax(axis=1) == 0).all()
    old = [part_b.train(x, y, steps, 5.0, 0.1) for steps in (300, 301)]
    assert not np.allclose(old[0][1], old[1][1])  # Step 4's step size keeps jumping


def test_bm25_matches_a_score_worked_out_by_hand():
    bm25 = step("06_bm25/search.py").BM25(["cat cat dog", "dog"], k1=1.5, b=0.75)
    # "cat" is in 1 of 2 documents: rarity = ln(1 + 1.5 / 1.5) = ln 2.
    # Its document has 3 words against an average of 2: size = 0.25 + 0.75 * 1.5 = 1.375.
    # Two mentions are worth 2 * 2.5 / (2 + 1.5 * 1.375).
    expected = np.log(2) * 5 / 4.0625
    assert np.allclose(bm25.scores("Cat?"), [expected, 0])
    assert bm25.rank("cat") == [0, 1]


def test_bm25_repeats_add_less_each_time_and_level_off():
    repeats = step("06_bm25/search.py").repeats
    worth = [repeats(n, 100, 100, k1=1.5, b=0.75) for n in (1, 2, 3, 1000)]
    assert np.isclose(worth[0], 1)
    assert worth[1] - worth[0] > worth[2] - worth[1] > 0
    assert 2.49 < worth[3] < 2.5


def test_bm25_settings_switch_repeats_and_length_off():
    repeats = step("06_bm25/search.py").repeats
    assert repeats(1, 50, 100, k1=0, b=0.75) == repeats(9, 500, 100, k1=0, b=0.75) == 1
    assert repeats(3, 50, 100, k1=1.5, b=0) == repeats(3, 500, 100, k1=1.5, b=0)
    assert repeats(3, 50, 100, k1=1.5, b=1) > repeats(3, 500, 100, k1=1.5, b=1)


def test_place_counts_better_documents_and_earlier_ties():
    place = step("06_bm25/compare.py").place
    assert [place([5, 9, 5, 1], i) for i in range(4)] == [2, 1, 3, 4]


def test_comparison_repeats_the_earlier_steps():
    compare = step("06_bm25/compare.py")
    documents = ["cat cat dog", "dog fish", "fish bird bird", "bird cat cat cat"]
    questions = ["dog cat", "a fish", "bird", "fish bird"]
    shared = compare.shared_words(questions, documents)
    tfidf = compare.tfidf(questions, documents)
    old_shared = step("02_keyword_search/search.py").recall_at
    old_tfidf = step("03_tfidf_search/search.py").recall(questions, documents, (1, 2, 3))
    for k in (1, 2, 3):
        assert compare.recall(shared, k) == old_shared(k, questions, documents)
        assert compare.recall(tfidf, k) == old_tfidf[k]


def test_wins_counts_questions_that_only_one_method_gets_right():
    assert step("06_bm25/compare.py").wins([1, 1, 1, 4, 2], [1, 3, 2, 1, 9]) == (2, 1)


def test_settings_are_chosen_without_seeing_the_second_half(monkeypatch):
    part_b = step("06_bm25/choose_settings.py")
    monkeypatch.setitem(sys.modules, "choose_settings", part_b)  # worker processes look it up
    documents = [f"topic{i} " + "filler " * i for i in range(8)]
    questions = [f"about topic{i}" for i in range(8)]
    seen = []
    score = part_b.score_settings
    monkeypatch.setattr(
        part_b, "score_settings", lambda q, d, s: seen.append((q, len(d), len(s))) or score(q, d, s)
    )
    result = part_b.run(questions, documents, half=4)
    assert seen == [(questions[:4], 8, 25)]  # half the questions, but every document
    assert result["chosen on second half"] == result["usual on second half"] == 1
    assert result["won and lost"] == (0, 0)


def test_tied_settings_go_to_the_pair_nearest_the_usual_one():
    choose = step("06_bm25/choose_settings.py").choose
    assert choose({(0, 0): 0.9, (1.5, 0.5): 0.9, (10, 1): 0.8}) == (1.5, 0.5)
    assert choose({(0, 0): 0.91, (1.5, 0.75): 0.9}) == (0, 0)


def test_splits_choose_on_one_half_and_check_on_the_other():
    splits = step("06_bm25/many_splits.py")
    usual, other = (1.5, 0.75), (0.5, 0.5)
    # Right for 75% of questions against 50%, so the other pair should lead on both halves.
    places = {usual: [1, 2] * 200, other: [1, 1, 1, 2] * 100}
    pair, chosen_half, other_half = splits.try_split(places, seed=0)
    assert pair == other
    assert np.isclose((chosen_half + other_half) / 2, 0.25)  # together they cover everyone once
    assert splits.try_split(places, seed=0) == (pair, chosen_half, other_half)


def test_choosing_among_equals_looks_like_a_win_only_on_the_first_half():
    """Every pair is right half the time, so any lead is luck. Fresh answers for each split."""
    splits = step("06_bm25/many_splits.py")
    rng = np.random.default_rng(0)
    settings = [(k1, b) for k1 in (0, 0.5, 1.5, 3) for b in (0, 0.5, 0.75)]
    leads = []
    for seed in range(300):
        places = {s: rng.integers(1, 3, 400).tolist() for s in settings}
        leads.append(splits.try_split(places, seed)[1:])
    first, second = np.mean(leads, axis=0)
    assert first > 0.03
    assert abs(second) < 0.01


def test_bootstrap_interval_is_centred_and_narrows_with_more_questions():
    interval = step("07_confidence/bootstrap.py").interval
    small, large = interval([1, 0] * 50, draws=1000), interval([1, 0] * 5000, draws=1000)
    assert small[0] < 0.5 < small[1] and large[0] < 0.5 < large[1]
    # 100 times the questions makes the interval about 10 times narrower.
    assert 8 < (small[1] - small[0]) / (large[1] - large[0]) < 12.5
    assert interval([1] * 30) == (1, 1)


def test_fast_intervals_agree_with_drawing_questions_one_by_one():
    slow = step("07_confidence/bootstrap.py").interval([1] * 180 + [0] * 20, draws=20000)
    fast = step("07_confidence/check_interval.py").fast_intervals
    quick = fast(np.array([180]), 200, 20000, np.random.default_rng(1))
    assert np.allclose(slow, quick.ravel(), atol=0.0051)  # one question out of 200


def test_coverage_is_honest_in_a_large_test():
    coverage = step("07_confidence/check_interval.py").coverage
    assert 0.92 < coverage(0.5, 1000, tests=1000, draws=500) < 0.98


def test_description_gives_the_score_its_interval_and_the_number_of_questions():
    text = step("07_confidence/earlier_scores.py").describe("name", [True, False] * 50)
    score, low, _, high = text.replace("(", "").replace(")", "").split()[1:5]
    assert score == "0.500" and float(low) < 0.5 < float(high)
    assert text.endswith("100 questions")


def test_coin_flips_match_the_exact_chance():
    p_value = step("07_confidence/coin_flips.py").p_value
    # Ten coins all landing the same way, either way: 2 in 1,024.
    assert np.isclose(p_value(10, 0), 2 / 1024, atol=0.0006)
    # Three or more of four heads, or three or more tails: 10 in 16.
    assert np.isclose(p_value(3, 1), 10 / 16, atol=0.006)
    assert p_value(1, 3) == p_value(3, 1)
    assert p_value(5, 5) == 1 and p_value(0, 0) == 1


def test_comparison_uses_only_the_questions_where_methods_differ():
    coins = step("07_confidence/coin_flips.py")
    ours = [True] * 50 + [True] * 12 + [False] * 2 + [False] * 36
    theirs = [True] * 50 + [False] * 12 + [True] * 2 + [False] * 36
    result = coins.compare(ours, theirs)
    assert (result["won"], result["lost"]) == (12, 2)
    assert np.isclose(result["gap"], 10) and 0 < result["low"] < 10 < result["high"]
    # Adding questions that both get right must not change the p-value.
    more = coins.compare(ours + [True] * 500, theirs + [True] * 500)
    assert more["p"] == result["p"] < 0.05


def test_exact_count_agrees_with_flipping_coins():
    exact = step("07_confidence/check_coin_flips.py").exact_p
    flipped = step("07_confidence/coin_flips.py").p_value
    for won, lost in [(30, 15), (2, 8), (0, 6), (7, 7), (0, 0)]:
        assert np.isclose(exact(won, lost), flipped(won, lost), atol=0.006)


def test_coin_flips_rarely_raise_a_false_alarm_and_notice_a_large_gap():
    noticed = step("07_confidence/check_coin_flips.py").share_noticed
    assert noticed(0, 1000) < 0.06
    assert noticed(0.03, 5000) > 0.99


def test_tuned_and_usual_settings_are_compared_on_the_second_half():
    steps = step("07_confidence/compare_steps.py")
    rng = np.random.default_rng(0)
    words = [f"word{i}" for i in range(300)]
    rows = []
    for i in range(40):
        text = rng.choice(words, 30).tolist()
        answer = ("yes", "no")[i % 2]
        rows.append({"question": " ".join(text[:4]), "abstract": " ".join(text), "answer": answer})
    tuned, usual = steps.second_half(rows, half=20)
    assert len(tuned) == len(usual) == 20
    data = [r["question"] for r in rows], [r["abstract"] for r in rows]
    assert usual == steps.bm25(*data)[20:]  # the questions not used for tuning


def test_corrections_by_hand():
    five = step("07_confidence/five_tests.py")
    assert np.allclose(five.bonferroni([0.01, 0.04, 0.5]), [0.03, 0.12, 1])
    assert np.allclose(five.holm([0.04, 0.01, 0.5]), [0.08, 0.03, 0.5])
    # 0.03 alone would become 0.03, but it may not overtake the smaller 0.02, now 0.04.
    assert np.allclose(five.holm([0.03, 0.02]), [0.04, 0.04])


def test_holm_controls_false_alarms_and_never_notices_less_than_bonferroni():
    five = step("07_confidence/five_tests.py")
    nothing = five.simulate(rounds=3000)
    alarms = {name: seen.any(axis=1).mean() for name, seen in nothing.items()}
    assert alarms["no correction"] > 0.1 and alarms["Holm"] < 0.06
    real = five.simulate(five.TRULY_BETTER, rounds=500)
    assert (real["Holm"] >= real["Bonferroni"]).all()
    assert (real["no correction"] >= real["Holm"]).all()
