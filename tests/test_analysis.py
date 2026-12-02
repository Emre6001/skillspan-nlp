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
