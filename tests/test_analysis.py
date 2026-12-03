from pathlib import Path

import pytest

from skillspan_nlp.analysis import (
    dataset_stats,
    format_spans,
    plot_label_distribution,
    plot_span_lengths,
)
from skillspan_nlp.data import load_split

FIXTURE = str(Path(__file__).parent / "fixtures" / "mini_skillspan.jsonl")


@pytest.fixture
def sents():
    return load_split("train", path=FIXTURE)


def test_dataset_stats_counts(sents):
    st = dataset_stats({"train": sents}, lost_spans={"train": 1})["train"]
    assert st["n_sentences"] == 6 and st["n_docs"] == 2
    assert st["n_sentences_with_span"] == 4
    assert st["n_spans"] == {"SKILL": 2, "KNOW": 3}
    assert st["mean_span_len"]["SKILL"] == pytest.approx(3.5)
    assert st["mean_span_len"]["KNOW"] == pytest.approx(4 / 3)
    assert st["sources"] == {"tech": 3, "house": 3}
    assert st["lost_spans"] == 1


def test_dataset_stats_without_lost(sents):
    assert "lost_spans" not in dataset_stats({"train": sents})["train"]


def test_format_spans():
    toks = ["Experience", "with", "machine", "learning", "."]
    tags = ["O", "O", "B-KNOW", "I-KNOW", "O"]
    assert format_spans(toks, tags) == "Experience with [machine learning]KNOW ."


def test_plots_write_files(sents, tmp_path):
    plot_span_lengths(sents, tmp_path / "len.png")
    plot_label_distribution(dataset_stats({"train": sents, "test": sents}), tmp_path / "dist.png")
    assert (tmp_path / "len.png").stat().st_size > 0
    assert (tmp_path / "dist.png").stat().st_size > 0


def test_plot_learning_curve_writes_file(tmp_path):
    from skillspan_nlp.analysis import plot_learning_curve, learning_curve_table

    rows = [
        {"model": m, "size": n, "seed": s, "test_f1_strict": 0.1 * k + 0.01 * s % 3}
        for k, n in enumerate([100, 500, 4800]) for m in ("bert", "jobbert")
        for s in ((13, 42, 2027) if n <= 500 else (42,))
    ]
    tab = learning_curve_table(rows)
    assert list(tab.columns) == ["model", "size", "mean", "std", "n_seeds"]
    assert tab[(tab["model"] == "bert") & (tab["size"] == 100)]["n_seeds"].item() == 3
    plot_learning_curve(rows, {"Qwen few-shot": 0.25}, tmp_path / "lc.png")
    assert (tmp_path / "lc.png").stat().st_size > 0


def test_results_table_one_row_per_method_in_given_order():
    from skillspan_nlp.analysis import results_table

    def m(x):
        return {t: {"p": x, "r": x, "f1": x + i / 10, "support": 1} for i, t in enumerate(("SKILL", "KNOW", "micro"))}

    tab = results_table({"CRF": {"strict": m(0.1), "partial": m(0.5)}, "BERT": {"strict": m(0.2), "partial": m(0.6)}})
    assert list(tab.index) == ["CRF", "BERT"]
    assert list(tab.columns) == [("strict", "SKILL"), ("strict", "KNOW"), ("strict", "micro"),
                                 ("partial", "SKILL"), ("partial", "KNOW"), ("partial", "micro")]
    assert tab.loc["BERT", ("strict", "micro")] == pytest.approx(0.4)
    assert tab.loc["CRF", ("partial", "SKILL")] == pytest.approx(0.5)


# --- Task 11: significance and error analysis ---

GOLD = [["B-KNOW", "O", "O", "O", "O", "O"],
        ["B-SKILL", "I-SKILL", "I-SKILL", "I-SKILL", "I-SKILL", "O"],
        ["O"] * 6]
PRED = [["B-KNOW", "O", "O", "O", "O", "B-KNOW"],  # 1 correct, 1 spurious
        ["B-SKILL", "I-SKILL", "O", "O", "O", "O"],  # boundary: 2 tokens instead of 5
        ["O"] * 6]


def test_errors_by_span_length_uses_the_length_of_each_span():
    from skillspan_nlp.analysis import errors_by

    t = errors_by(GOLD, {"m": PRED}, "span_length").set_index("group")
    assert list(t.index) == ["1", "2", "3", "4+"]
    assert (t.loc["1", "support"], t.loc["1", "correct"], t.loc["1", "spurious"]) == (1, 1, 1)
    assert t.loc["1", "f1"] == pytest.approx(2 / 3)
    assert (t.loc["4+", "support"], t.loc["4+", "r"]) == (1, 0.0)
    assert t.loc["2", "boundary"] == 1  # the prediction is 2 tokens long


def test_errors_by_type_and_source_add_up_to_error_categories():
    from skillspan_nlp.analysis import errors_by
    from skillspan_nlp.evaluate import error_categories

    total = error_categories(GOLD, PRED)
    for t in (errors_by(GOLD, {"m": PRED}, "type"),
              errors_by(GOLD, {"m": PRED}, "source", sources=["tech", "house", "house"])):
        assert {k: t[k].sum() for k in total} == total
    assert set(t["group"]) == {"tech", "house"}


def test_errors_by_unknown_key():
    from skillspan_nlp.analysis import errors_by

    with pytest.raises(ValueError):
        errors_by(GOLD, {"m": PRED}, "colour")


def test_dedup_scores_leaves_out_the_given_sentences():
    from skillspan_nlp.analysis import dedup_scores

    r = dedup_scores(GOLD, PRED, sent_ids=[0, 1, 2], dup_ids={1})
    assert r["n"] == 2 and r["strict"]["SKILL"]["support"] == 0 and r["strict"]["KNOW"]["support"] == 1
    assert r["strict"]["micro"]["f1"] == pytest.approx(2 / 3)


def test_significance_table_has_intervals_and_pairs():
    from skillspan_nlp.analysis import significance

    scores, pairs = significance(GOLD, {"gold": GOLD, "m": PRED}, [0, 1, 2], [("gold", "m")], n=50)
    assert list(scores.index) == ["gold", "m"] and scores.loc["gold", "f1"] == 1.0
    assert list(pairs.columns) == ["a", "b", "diff", "ci_low", "ci_high", "p_value"]
    assert pairs.loc[0, "diff"] == pytest.approx(1.0 - scores.loc["m", "f1"])


def test_qualitative_examples_only_shows_sentences_with_an_error():
    from skillspan_nlp.analysis import qualitative_examples
    from skillspan_nlp.data import Sentence

    sents = [Sentence(i, i, ["a|b", "c", "d", "e", "f", "g"], g, "tech") for i, g in enumerate(GOLD)]
    md = qualitative_examples(sents, GOLD, {"m": PRED}, n=12, seed=42)
    lines = md.splitlines()
    assert lines[0] == "| # | gold | m | comment |" and len(lines) == 2 + 2  # sentence 2 has no error
    assert r"a\|b" in md  # a pipe would break the markdown table


def test_boundary_directions():
    from skillspan_nlp.analysis import boundary_directions

    gold = [["O", "B-SKILL", "I-SKILL", "O"]] * 3 + [["B-KNOW", "O", "B-KNOW", "O"]]
    pred = [["O", "O", "B-SKILL", "O"], ["B-SKILL", "I-SKILL", "I-SKILL", "O"], ["O", "O", "B-SKILL", "I-SKILL"],
            ["B-KNOW", "I-KNOW", "I-KNOW", "O"]]  # the last one covers two gold spans
    assert boundary_directions(gold, pred) == {"too_short": 1, "too_long": 2, "shifted": 1}


def test_plot_size_cost_f1_writes_png(tmp_path):
    from skillspan_nlp.analysis import plot_size_cost_f1

    rows = [
        {"method": "BERT", "params": 1.08e8, "f1": 0.56, "cost": 0.05, "approach": "fine-tuned"},
        {"method": "Qwen", "params": 4.0e9, "f1": 0.51, "cost": 2.0, "approach": "general LLM"},
    ]
    path = tmp_path / "headline.png"
    plot_size_cost_f1(rows, path, references={"CRF": 0.38})
    assert path.exists() and path.stat().st_size > 1000


def test_plot_size_cost_f1_rejects_unknown_approach(tmp_path):
    from skillspan_nlp.analysis import plot_size_cost_f1

    with pytest.raises(ValueError):
        plot_size_cost_f1([{"method": "X", "params": 1e8, "f1": 0.5, "cost": 1.0, "approach": "other"}],
                          tmp_path / "x.png")
