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
