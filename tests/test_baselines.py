from pathlib import Path

import pytest

from skillspan_nlp.baselines import CRFTagger, DictionaryTagger, tune_crf, word2features
from skillspan_nlp.data import Sentence, load_split

FIXTURE = str(Path(__file__).parent / "fixtures" / "mini_skillspan.jsonl")


def dummy_pos(tokens):
    return ["NOUN"] * len(tokens)


@pytest.fixture
def train():
    return load_split("train", path=FIXTURE)


def S(tokens):
    return Sentence(9, 0, tokens, ["O"] * len(tokens), "tech")


def test_dictionary_tags_known_phrase_case_insensitive(train):
    pred = DictionaryTagger().fit(train).predict([S(["We", "use", "PYTHON", "daily"])])
    assert pred == [["O", "O", "B-KNOW", "O"]]


def test_dictionary_longest_match_wins():
    tr = [
        Sentence(0, 0, ["learning"], ["B-KNOW"], "tech"),
        Sentence(0, 1, ["machine", "learning"], ["B-KNOW", "I-KNOW"], "tech"),
    ]
    pred = DictionaryTagger().fit(tr).predict([S(["machine", "learning", "rocks"])])
    assert pred == [["B-KNOW", "I-KNOW", "O"]]


def test_dictionary_majority_type():
    tr = [
        Sentence(0, 0, ["design"], ["B-SKILL"], "tech"),
        Sentence(0, 1, ["design"], ["B-SKILL"], "tech"),
        Sentence(0, 2, ["design"], ["B-KNOW"], "tech"),
    ]
    assert DictionaryTagger().fit(tr).predict([S(["design"])]) == [["B-SKILL"]]


def test_dictionary_no_overlapping_matches():
    tr = [
        Sentence(0, 0, ["a", "b"], ["B-KNOW", "I-KNOW"], "tech"),
        Sentence(0, 1, ["b", "c"], ["B-KNOW", "I-KNOW"], "tech"),
    ]
    assert DictionaryTagger().fit(tr).predict([S(["a", "b", "c"])]) == [["B-KNOW", "I-KNOW", "O"]]


def test_word2features_keys_and_edges():
    f0 = word2features(["Python", "rocks"], ["PROPN", "VERB"], 0)
    for k in ["lower", "suffix2", "suffix3", "shape", "is_title", "is_upper", "is_digit", "pos",
              "+1:lower", "+2:lower", "-1:lower", "-2:lower"]:
        assert k in f0, k
    assert f0["-1:lower"] == "BOS" and f0["+2:lower"] == "EOS"
    assert f0["lower"] == "python" and f0["shape"] == "Xxxxxx" and f0["+1:lower"] == "rocks"


def test_crf_fit_predict_lengths(train):
    crf = CRFTagger(0.1, 0.1, pos_fn=dummy_pos).fit(train)
    pred = crf.predict(train)
    assert [len(p) for p in pred] == [len(s.tokens) for s in train]
    assert all(t in {"O", "B-SKILL", "I-SKILL", "B-KNOW", "I-KNOW"} for p in pred for t in p)


def test_tune_crf_returns_best_and_rows(train):
    best, rows = tune_crf(train, train, {"c1": [0.01, 0.5], "c2": [0.01]}, pos_fn=dummy_pos)
    assert len(rows) == 2 and set(best) >= {"c1", "c2", "val_f1"}
    assert best["val_f1"] == max(r["val_f1"] for r in rows)


def test_dictionary_tie_prefers_skill():
    tr = [
        Sentence(0, 0, ["design"], ["B-KNOW"], "tech"),
        Sentence(0, 1, ["design"], ["B-SKILL"], "tech"),
    ]
    assert DictionaryTagger().fit(tr).predict([S(["design"])]) == [["B-SKILL"]]
