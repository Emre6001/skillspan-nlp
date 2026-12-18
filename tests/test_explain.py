import numpy as np
import pytest

from skillspan_nlp.finetune import LABELS

TINY = "hf-internal-testing/tiny-random-bert"


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    d = tmp_path_factory.mktemp("tiny_explain")
    tok = AutoTokenizer.from_pretrained(TINY)
    model = AutoModelForTokenClassification.from_pretrained(
        TINY, num_labels=len(LABELS), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
    )
    tok.save_pretrained(d)
    model.save_pretrained(d)
    return str(d)


@pytest.mark.slow
def test_one_score_per_word(tiny_dir):
    from skillspan_nlp.explain import ig_attributions

    words = ["Experience", "with", "Kubernetes", "is", "required"]
    attrs = ig_attributions(tiny_dir, words, 2, "B-KNOW", n_steps=20)
    assert [w for w, _ in attrs] == words
    assert all(isinstance(s, float) for _, s in attrs)


@pytest.mark.slow
def test_completeness(tiny_dir):
    # IG axiom: the attributions add up to f(x) - f(baseline)
    from skillspan_nlp.explain import ig_explain

    r = ig_explain(tiny_dir, ["Strong", "Python", "skills"], 1, "B-KNOW", n_steps=50)
    total = sum(r["scores"]) + r["special_tokens"]
    gap = r["f_input"] - r["f_baseline"]
    assert total == pytest.approx(gap, rel=0.05, abs=1e-3)
    assert r["completeness_error"] == pytest.approx(abs(total - gap), abs=1e-6)


@pytest.mark.slow
def test_unknown_label_rejected(tiny_dir):
    from skillspan_nlp.explain import ig_attributions

    with pytest.raises(ValueError):
        ig_attributions(tiny_dir, ["a", "b"], 0, "B-FOO")


def test_plot_attributions_writes_png(tmp_path):
    from skillspan_nlp.explain import plot_attributions

    path = tmp_path / "ig.png"
    plot_attributions([("Strong", 0.1), ("Python", 0.8), ("skills", -0.2)], "B-KNOW at Python", path,
                      highlight=1)
    assert path.exists() and path.stat().st_size > 1000


def test_plot_umap_writes_png(tmp_path):
    from skillspan_nlp.explain import plot_umap

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (30, 8)), rng.normal(3, 1, (30, 8))])
    path = tmp_path / "umap.png"
    plot_umap(X, ["SKILL"] * 30 + ["KNOW"] * 30, path)
    assert path.exists() and path.stat().st_size > 1000
