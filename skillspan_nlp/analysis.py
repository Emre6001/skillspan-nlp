"""Tables and figures for the report and notebook."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; notebooks still show figures via display()
import matplotlib.pyplot as plt
import seaborn as sns

from .data import TYPES, Sentence, spans_from_bio
from .evaluate import ERROR_TYPES, _prf, bootstrap, score, span_outcomes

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


def significance(gold, preds: dict[str, list], doc_ids, pairs: list[tuple[str, str]], n: int = 1000):
    """Strict micro F1 with 95% CI per method, and paired tests (a - b) for the given pairs.
    Bootstrap over job ads. A p-value of 0 means "below 2/n"."""
    import pandas as pd

    scores = pd.DataFrame({m: bootstrap(gold, p, None, doc_ids, n=n)["a"] for m, p in preds.items()}).T
    rows = []
    for a, b in pairs:
        r = bootstrap(gold, preds[a], preds[b], doc_ids, n=n)
        rows.append({"a": a, "b": b, "diff": r["diff"]["f1"], "ci_low": r["diff"]["ci_low"],
                     "ci_high": r["diff"]["ci_high"], "p_value": r["p_value"]})
    return scores, pd.DataFrame(rows)


def errors_by(gold, preds: dict[str, list], key: str, sources: list[str] | None = None):
    """Strict P/R/F1 and error categories per group. Predicted spans count in their own group
    (their length or type), missed spans in the group of the gold span."""
    import pandas as pd

    groups = {"type": list(TYPES), "span_length": ["1", "2", "3", "4+"],
              "source": sorted(set(sources or []))}
    if key not in groups:
        raise ValueError(f"unknown key {key!r}")

    def group_of(span, i):
        if key == "type":
            return span.type
        if key == "source":
            return sources[i]
        return str(len(span)) if len(span) < 4 else "4+"

    rows = []
    for method, pred in preds.items():
        counts = {g: dict.fromkeys((*ERROR_TYPES, "n_gold"), 0) for g in groups[key]}
        for i, (g_tags, p_tags) in enumerate(zip(gold, pred, strict=True)):
            for sp in spans_from_bio(g_tags):
                counts[group_of(sp, i)]["n_gold"] += 1
            for sp, category in span_outcomes(g_tags, p_tags):
                counts[group_of(sp, i)][category] += 1
        for g, c in counts.items():
            n_pred = c["correct"] + c["boundary"] + c["wrong_type"] + c["spurious"]
            rows.append({"method": method, "group": g, **_prf(c["correct"], n_pred, c["n_gold"]),
                         **{e: c[e] for e in ERROR_TYPES}})
    return pd.DataFrame(rows)


def boundary_directions(gold, pred) -> dict[str, int]:
    """Boundary errors split by how the prediction relates to the first gold span of the same type it
    overlaps: inside it (too short), around it (too long), or partly beside it (shifted)."""
    out = {"too_short": 0, "too_long": 0, "shifted": 0}
    for g_tags, p_tags in zip(gold, pred, strict=True):
        gs = spans_from_bio(g_tags)
        for sp, category in span_outcomes(g_tags, p_tags):
            if category != "boundary":
                continue
            g = next(g for g in gs if g.type == sp.type and g.start < sp.end and sp.start < g.end)
            if g.start <= sp.start and sp.end <= g.end:
                out["too_short"] += 1
            elif sp.start <= g.start and g.end <= sp.end:
                out["too_long"] += 1
            else:
                out["shifted"] += 1
    return out


def dedup_scores(gold, pred, sent_ids: list[int], dup_ids: set[int]) -> dict:
    """Scores without the test sentences that also occur in train."""
    keep = [i for i, sid in enumerate(sent_ids) if sid not in dup_ids]
    g, p = [gold[i] for i in keep], [pred[i] for i in keep]
    return {"n": len(keep), "strict": score(g, p), "partial": score(g, p, mode="partial")}


def qualitative_examples(sents: list[Sentence], gold, preds: dict[str, list], n: int = 12, seed: int = 42) -> str:
    """Markdown table of random sentences where at least one method is wrong (comment left empty)."""
    wrong = [i for i, g in enumerate(gold) if any(p[i] != g for p in preds.values())]
    rows = sorted(random.Random(seed).sample(wrong, min(n, len(wrong))))
    cell = lambda i, tags: format_spans(sents[i].tokens, tags).replace("|", r"\|")  # noqa: E731
    head = ["#", "gold", *preds, "comment"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i in rows:
        lines.append("| " + " | ".join([str(sents[i].sent_id), cell(i, gold[i]),
                                        *(cell(i, p[i]) for p in preds.values()), ""]) + " |")
    return "\n".join(lines)


def plot_errors_by_type(errors: dict[str, dict[str, int]], path) -> None:
    """Number of errors per category (correct spans left out), one bar per method."""
    rows = [(m, e, c[e]) for m, c in errors.items() for e in ERROR_TYPES if e != "correct"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sns.barplot(x=[r[1].replace("_", " ") for r in rows], y=[r[2] for r in rows], hue=[r[0] for r in rows], ax=ax)
    ax.set(xlabel="", ylabel="spans (test)", title="Errors by category")
    ax.legend(frameon=False)
    _save(fig, path)


def plot_f1_by_span_length(table, path) -> None:
    """Strict F1 per span length, from errors_by(..., "span_length")."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sns.barplot(data=table, x="group", y="f1", hue="method", ax=ax)
    ax.set(xlabel="span length (tokens)", ylabel="strict F1 (test)", title="F1 by span length", ylim=(0, 1))
    ax.legend(frameon=False)
    _save(fig, path)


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


APPROACH_COLORS = {"fine-tuned": "#2ca02c", "zero-shot small": "#9467bd",
                   "general LLM": "#d62728", "specialist LLM": "#ff7f0e"}


def plot_size_cost_f1(rows: list[dict], path, references: dict[str, float] | None = None) -> None:
    """Headline figure: strict F1 vs parameter count (log x); marker area grows with the cost
    per 1,000 ads; colour = approach. `references` adds labelled horizontal lines (e.g. the CRF).
    Optional per row: "label" (text shown) and "offset" (label position in points)."""
    for r in rows:
        if r["approach"] not in APPROACH_COLORS:
            raise ValueError(f"unknown approach {r['approach']!r}")
    top = max(r["cost"] for r in rows)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for r in rows:
        ax.scatter(r["params"], r["f1"], s=60 + 900 * r["cost"] / top, color=APPROACH_COLORS[r["approach"]],
                   alpha=0.75, edgecolor="black", linewidth=0.5)
        ax.annotate(r.get("label", r["method"]), (r["params"], r["f1"]), xytext=r.get("offset", (7, 4)),
                    textcoords="offset points", fontsize=8)
    for name, value in (references or {}).items():
        ax.axhline(value, linestyle=":", color="gray")
        ax.text(0.01, value, name, transform=ax.get_yaxis_transform(), va="bottom", fontsize=8, color="gray")
    for approach, color in APPROACH_COLORS.items():
        if any(r["approach"] == approach for r in rows):
            ax.scatter([], [], color=color, label=approach)
    ax.set_xscale("log")
    xs = [r["params"] for r in rows]
    ax.set_xlim(min(xs) / 1.6, max(xs) * 12)  # room for the labels on the right
    ax.set(xlabel="parameters (log scale)", ylabel="test strict F1",
           title="F1 vs model size (marker size = cost per 1,000 ads)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, path)
