"""Tables and figures for the report and notebook."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; notebooks still show figures via display()
import matplotlib.pyplot as plt
import seaborn as sns

from .data import TYPES, Sentence, spans_from_bio

TYPE_COLORS = {"SKILL": "#1f77b4", "KNOW": "#ff7f0e"}


def format_spans(tokens: list[str], tags: list[str]) -> str:
    """Plain-text rendering with spans in brackets: 'with [machine learning]KNOW .'"""
    out, i = [], 0
    for sp in spans_from_bio(tags):
        out.extend(tokens[i : sp.start])
        out.append(f"[{' '.join(tokens[sp.start:sp.end])}]{sp.type}")
        i = sp.end
    out.extend(tokens[i:])
    return " ".join(out)


def dataset_stats(splits: dict[str, list[Sentence]], lost_spans: dict[str, int] | None = None) -> dict:
    """Per-split counts used in the Dataset section of the report."""
    stats = {}
    for name, sents in splits.items():
        spans = [sp for s in sents for sp in spans_from_bio(s.tags)]
        by_type = {t: [len(sp) for sp in spans if sp.type == t] for t in TYPES}
        st = {
            "n_sentences": len(sents),
            "n_docs": len({s.doc_id for s in sents}),
            "n_tokens": sum(len(s.tokens) for s in sents),
            "n_sentences_with_span": sum(1 for s in sents if any(t != "O" for t in s.tags)),
            "n_spans": {t: len(v) for t, v in by_type.items()},
            "mean_span_len": {t: (sum(v) / len(v) if v else 0.0) for t, v in by_type.items()},
            "sources": dict(Counter(s.source for s in sents)),
        }
        if lost_spans is not None and name in lost_spans:
            st["lost_spans"] = lost_spans[name]
        stats[name] = st
    return stats


def plot_span_lengths(sents: list[Sentence], path) -> None:
    """Histogram of span length (tokens) per type."""
    lengths = {t: [] for t in TYPES}
    for s in sents:
        for sp in spans_from_bio(s.tags):
            lengths[sp.type].append(len(sp))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    maxlen = max([1] + [max(v) for v in lengths.values() if v])
    bins = range(1, min(maxlen, 15) + 2)
    for t in TYPES:
        ax.hist([min(x, 15) for x in lengths[t]], bins=bins, alpha=0.6, label=t,
                color=TYPE_COLORS[t], align="left")
    ax.set_xlabel("span length in tokens (15 = 15+)")
    ax.set_ylabel("number of spans")
    ax.legend()
    _save(fig, path)


def plot_label_distribution(stats: dict, path) -> None:
    """Number of spans per type per split."""
    rows = [(split, t, st["n_spans"][t]) for split, st in stats.items() for t in TYPES]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.barplot(x=[r[0] for r in rows], y=[r[2] for r in rows], hue=[r[1] for r in rows],
                palette=TYPE_COLORS, ax=ax)
    ax.set_ylabel("number of spans")
    _save(fig, path)


def _save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def results_table(methods: dict[str, dict]):
    """F1 per method (rows) and matching mode x span type (columns).

    `methods` maps a display name to {"strict": score(...), "partial": score(..., mode="partial")}."""
    import pandas as pd

    cols = [(mode, t) for mode in ("strict", "partial") for t in (*TYPES, "micro")]
    return pd.DataFrame([[m[mode][t]["f1"] for mode, t in cols] for m in methods.values()],
                        index=list(methods), columns=pd.MultiIndex.from_tuples(cols))


def learning_curve_table(rows: list[dict], metric: str = "test_f1_strict"):
    """Mean and std of a metric over seeds, per model and training size."""
    import pandas as pd

    df = pd.DataFrame(rows)
    g = df.groupby(["model", "size"])[metric]
    out = pd.DataFrame({"mean": g.mean(), "std": g.std().fillna(0.0), "n_seeds": g.count()}).reset_index()
    return out[["model", "size", "mean", "std", "n_seeds"]]


def plot_learning_curve(rows: list[dict], llm_lines: dict[str, float], path,
                        metric: str = "test_f1_strict") -> None:
    """F1 vs number of training sentences (log x), mean +- std over seeds; LLMs as dashed lines."""
    tab = learning_curve_table(rows, metric)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for model, sub in tab.groupby("model"):
        sub = sub.sort_values("size")
        ax.errorbar(sub["size"], sub["mean"], yerr=sub["std"], marker="o", capsize=3, label=model)
    styles = ["--", ":", "-."]
    for i, (name, value) in enumerate(llm_lines.items()):
        ax.axhline(value, linestyle=styles[i % len(styles)], color="gray", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("training sentences (log scale)")
    ax.set_ylabel("test strict F1" if metric == "test_f1_strict" else metric)
    ax.legend(fontsize=8)
    _save(fig, path)
