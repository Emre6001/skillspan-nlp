"""Span-level evaluation: strict and partial P/R/F1, error categories, document bootstrap.

strict  - a predicted span is correct only if start, end and type all match a gold span
          (the standard CoNLL / seqeval definition).
partial - a predicted span is correct if it overlaps a not-yet-matched gold span of the
          same type (one-to-one, greedy left to right). Shows "right idea, wrong boundary".
"""

from __future__ import annotations

import random
from collections import defaultdict

from .data import TYPES, Span, spans_from_bio


def _check(gold, pred):
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold sentences vs {len(pred)} predicted")
    for i, (g, p) in enumerate(zip(gold, pred)):
        if len(g) != len(p):
            raise ValueError(f"sentence {i}: {len(g)} gold tags vs {len(p)} predicted")


def _overlap(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def _sentence_counts(g_tags, p_tags, mode) -> dict[str, list[int]]:
    """Per type: [true positives, n predicted, n gold] for one sentence."""
    gold, pred = spans_from_bio(g_tags), spans_from_bio(p_tags)
    counts = {t: [0, 0, 0] for t in TYPES}
    for sp in pred:
        counts[sp.type][1] += 1
    for sp in gold:
        counts[sp.type][2] += 1
    if mode == "strict":
        gset = set(gold)
        for sp in pred:
            if sp in gset:
                counts[sp.type][0] += 1
    elif mode == "partial":
        used = [False] * len(gold)
        for sp in pred:
            for j, g in enumerate(gold):
                if not used[j] and g.type == sp.type and _overlap(g, sp):
                    used[j] = True
                    counts[sp.type][0] += 1
                    break
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return counts


def _prf(tp: int, npred: int, ngold: int) -> dict:
    p = tp / npred if npred else 0.0
    r = tp / ngold if ngold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"p": p, "r": r, "f1": f1, "support": ngold}


def _from_totals(tot: dict[str, list[int]]) -> dict:
    out = {t: _prf(*tot[t]) for t in TYPES}
    out["micro"] = _prf(*(sum(tot[t][k] for t in TYPES) for k in range(3)))
    return out


def score(gold: list[list[str]], pred: list[list[str]], mode: str = "strict") -> dict:
    """P/R/F1 per type (SKILL, KNOW) and micro-averaged."""
    _check(gold, pred)
    tot = {t: [0, 0, 0] for t in TYPES}
    for g, p in zip(gold, pred):
        for t, c in _sentence_counts(g, p, mode).items():
            for k in range(3):
                tot[t][k] += c[k]
    return _from_totals(tot)


ERROR_TYPES = ("correct", "boundary", "wrong_type", "missed", "spurious")


def span_outcomes(g_tags: list[str], p_tags: list[str]) -> list[tuple[Span, str]]:
    """Label each predicted span (correct / boundary / wrong_type / spurious), plus each gold
    span that no prediction touches (missed)."""
    gs, ps = spans_from_bio(g_tags), spans_from_bio(p_tags)
    gset, out = set(gs), []
    for sp in ps:
        if sp in gset:
            out.append((sp, "correct"))
        elif any(_overlap(sp, g) and g.type == sp.type for g in gs):
            out.append((sp, "boundary"))
        elif any(_overlap(sp, g) for g in gs):
            out.append((sp, "wrong_type"))
        else:
            out.append((sp, "spurious"))
    out += [(g, "missed") for g in gs if not any(_overlap(g, p) for p in ps)]
    return out


def error_categories(gold: list[list[str]], pred: list[list[str]]) -> dict[str, int]:
    """How many spans fall in each category of `span_outcomes`."""
    _check(gold, pred)
    out = dict.fromkeys(ERROR_TYPES, 0)
    for g_tags, p_tags in zip(gold, pred):
        for _, category in span_outcomes(g_tags, p_tags):
            out[category] += 1
    return out


def _doc_totals(gold, pred, doc_ids, mode):
    per_doc: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    for g, p, d in zip(gold, pred, doc_ids):
        c = _sentence_counts(g, p, mode)
        for k in range(3):
            per_doc[d][k] += sum(c[t][k] for t in TYPES)
    return per_doc


def _f1(tp, npred, ngold) -> float:
    return _prf(tp, npred, ngold)["f1"]


def bootstrap(gold, pred_a, pred_b, doc_ids, n: int = 1000, seed: int = 42, mode: str = "strict") -> dict:
    """Paired bootstrap over documents (job ads): 95% CIs of micro F1 and, if pred_b is
    given, the difference a - b with its CI and a two-sided p-value."""
    _check(gold, pred_a)
    docs = sorted(set(doc_ids))
    systems = {"a": _doc_totals(gold, pred_a, doc_ids, mode)}
    if pred_b is not None:
        _check(gold, pred_b)
        systems["b"] = _doc_totals(gold, pred_b, doc_ids, mode)

    def f1_of(tot, sample):
        s = [0, 0, 0]
        for d in sample:
            for k in range(3):
                s[k] += tot[d][k]
        return _f1(*s)

    point = {k: f1_of(v, docs) for k, v in systems.items()}
    rng = random.Random(seed)
    samples = {k: [] for k in systems}
    for _ in range(n):
        sample = [rng.choice(docs) for _ in docs]
        for k, tot in systems.items():
            samples[k].append(f1_of(tot, sample))

    def ci(xs):
        xs = sorted(xs)
        return xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]

    out = {}
    for k in systems:
        lo, hi = ci(samples[k])
        out[k] = {"f1": point[k], "ci_low": lo, "ci_high": hi}
    if pred_b is not None:
        observed = point["a"] - point["b"]
        lo, hi = ci([x - y for x, y in zip(samples["a"], samples["b"])])
        out["diff"] = {"f1": observed, "ci_low": lo, "ci_high": hi}
        if observed == 0:
            out["p_value"] = 1.0
        else:
            flips = sum(
                1 for x, y in zip(samples["a"], samples["b"]) if (x - y) * observed <= 0
            )
            out["p_value"] = min(1.0, 2 * flips / n)
    return out
