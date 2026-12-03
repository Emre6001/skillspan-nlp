import random

import pytest
from seqeval.metrics import f1_score as seqeval_f1

from skillspan_nlp.data import Span, bio_from_spans
from skillspan_nlp.evaluate import bootstrap, error_categories, score

G = ["B-SKILL", "I-SKILL", "O", "B-KNOW"]


def test_strict_perfect():
    r = score([G], [G])
    assert r["micro"]["f1"] == 1.0
    assert r["SKILL"]["support"] == 1 and r["KNOW"]["support"] == 1


def test_strict_boundary_is_wrong():
    r = score([["B-SKILL", "I-SKILL", "I-SKILL"]], [["B-SKILL", "I-SKILL", "O"]])
    assert r["micro"]["f1"] == 0.0


def test_partial_boundary_counts():
    r = score([["B-SKILL", "I-SKILL", "I-SKILL"]], [["B-SKILL", "I-SKILL", "O"]], mode="partial")
    assert r["micro"]["f1"] == 1.0


def test_partial_requires_same_type():
    r = score([["B-SKILL", "I-SKILL"]], [["B-KNOW", "I-KNOW"]], mode="partial")
    assert r["micro"]["f1"] == 0.0


def test_partial_is_one_to_one():
    # two predicted pieces inside one gold span: only one can match
    r = score([["B-SKILL", "I-SKILL", "I-SKILL"]], [["B-SKILL", "O", "B-SKILL"]], mode="partial")
    assert r["micro"]["p"] == 0.5 and r["micro"]["r"] == 1.0


def test_per_type_scores():
    r = score([G], [["B-SKILL", "I-SKILL", "O", "O"]])
    assert r["SKILL"]["f1"] == 1.0 and r["KNOW"]["f1"] == 0.0 and r["micro"]["r"] == 0.5


def test_no_predictions_no_crash():
    r = score([["B-KNOW"]], [["O"]])
    assert r["micro"]["p"] == 0.0 and r["micro"]["f1"] == 0.0


def test_empty_gold_and_pred_no_crash():
    r = score([["O", "O"]], [["O", "O"]])
    assert r["micro"]["f1"] == 0.0 and r["micro"]["support"] == 0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score([["O", "O"]], [["O"]])


def test_strict_matches_seqeval_on_random_valid_sequences():
    rng = random.Random(0)

    def rand_tags(n):
        spans, i = [], 0
        while i < n:
            if rng.random() < 0.3:
                ln = rng.randint(1, 3)
                spans.append(Span(i, min(n, i + ln), rng.choice(["SKILL", "KNOW"])))
                i += ln
            i += 1
        return bio_from_spans(spans, n)

    gold = [rand_tags(rng.randint(3, 15)) for _ in range(200)]
    pred = [rand_tags(len(g)) if rng.random() < 0.5 else list(g) for g in gold]
    assert score(gold, pred)["micro"]["f1"] == pytest.approx(seqeval_f1(gold, pred))


def test_error_categories():
    gold = [bio_from_spans([Span(0, 3, "SKILL"), Span(4, 5, "KNOW")], 8)]
    pred = [bio_from_spans([Span(0, 2, "SKILL"), Span(4, 5, "SKILL"), Span(6, 7, "KNOW")], 8)]
    assert error_categories(gold, pred) == {
        "correct": 0, "boundary": 1, "wrong_type": 1, "missed": 0, "spurious": 1,
    }


def test_error_categories_missed_and_correct():
    gold = [bio_from_spans([Span(0, 1, "KNOW"), Span(2, 4, "SKILL")], 5)]
    pred = [bio_from_spans([Span(0, 1, "KNOW")], 5)]
    assert error_categories(gold, pred) == {
        "correct": 1, "boundary": 0, "wrong_type": 0, "missed": 1, "spurious": 0,
    }


def _toy_corpus(seed=1, n_docs=20):
    rng = random.Random(seed)
    gold, pred_a, pred_b, docs = [], [], [], []
    for d in range(n_docs):
        for _ in range(3):
            g = bio_from_spans([Span(0, 2, "SKILL"), Span(3, 4, "KNOW")], 6)
            gold.append(g)
            pred_a.append(g if rng.random() < 0.8 else ["O"] * 6)
            pred_b.append(g if rng.random() < 0.3 else ["O"] * 6)
            docs.append(d)
    return gold, pred_a, pred_b, docs


def test_bootstrap_identical_systems_p_value_high():
    gold, a, _, docs = _toy_corpus()
    r = bootstrap(gold, a, a, docs)
    assert r["p_value"] > 0.5


def test_bootstrap_clearly_better_system_low_p():
    gold, a, b, docs = _toy_corpus()
    r = bootstrap(gold, a, b, docs)
    assert r["a"]["f1"] > r["b"]["f1"] and r["p_value"] < 0.05


def test_bootstrap_ci_contains_point_estimate():
    gold, a, _, docs = _toy_corpus()
    r = bootstrap(gold, a, None, docs)
    assert r["a"]["ci_low"] <= r["a"]["f1"] <= r["a"]["ci_high"]
    assert "b" not in r and "p_value" not in r


def test_bootstrap_deterministic():
    gold, a, b, docs = _toy_corpus()
    assert bootstrap(gold, a, b, docs, n=200) == bootstrap(gold, a, b, docs, n=200)


def test_bootstrap_reports_interval_of_the_difference():
    gold = [["B-SKILL", "O"]] * 20
    good, bad = gold, [["O", "O"]] * 20
    r = bootstrap(gold, good, bad, list(range(20)), n=100)
    assert r["diff"] == {"f1": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    assert "diff" not in bootstrap(gold, good, None, list(range(20)), n=10)
