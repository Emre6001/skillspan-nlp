"""Significance, error analysis and duplicate-free scores on the test set (no GPU needed).

  python scripts/run_analysis.py

Reads results/predictions/*__test.jsonl. Writes results/metrics/qualitative.md only if it does not
exist yet, so hand-written comments are never overwritten.
"""

from skillspan_nlp import analysis, io
from skillspan_nlp.data import load_split
from skillspan_nlp.evaluate import error_categories, score

METHODS = {"Dictionary": "dictionary", "GLiNER2.5": "gliner", "CRF": "crf", "BERT": "bert", "JobBERT": "jobbert",
           "Qwen3-4B (0-shot)": "qwen_k0_none", "Qwen3-4B (10-shot)": "qwen_k10_nearest",
           "NuExtract3 (10-shot)": "nuextract_k10_nearest"}
PAIRS = [("JobBERT", "BERT"), ("JobBERT", "CRF"), ("BERT", "CRF"),
         ("JobBERT", "Qwen3-4B (10-shot)"), ("BERT", "Qwen3-4B (10-shot)"),
         ("JobBERT", "NuExtract3 (10-shot)"), ("BERT", "NuExtract3 (10-shot)"),
         ("Qwen3-4B (10-shot)", "NuExtract3 (10-shot)"), ("Qwen3-4B (10-shot)", "Qwen3-4B (0-shot)"),
         ("Qwen3-4B (10-shot)", "CRF"), ("NuExtract3 (10-shot)", "CRF"), ("Qwen3-4B (0-shot)", "CRF")]
PLOTTED = ["CRF", "BERT", "JobBERT", "Qwen3-4B (10-shot)", "NuExtract3 (10-shot)"]


def main():
    res = io.results_dir()
    met, fig = res / "metrics", res / "figures"
    sents = load_split("test")
    gold = [s.tags for s in sents]
    preds = {}
    for name, file in METHODS.items():
        rows = {r["sent_id"]: r["tags"] for r in io.read_jsonl(res / "predictions" / f"{file}__test.jsonl")}
        preds[name] = [rows[s.sent_id] for s in sents]

    scores, pairs = analysis.significance(gold, preds, [s.doc_id for s in sents], PAIRS)
    io.write_json(met / "significance.json", {"n_docs": len({s.doc_id for s in sents}), "n_resamples": 1000,
                                              "scores": scores.to_dict("index"), "pairs": pairs.to_dict("records")})

    cats = {m: error_categories(gold, p) for m, p in preds.items()}
    by = {k: analysis.errors_by(gold, preds, k, sources=[s.source for s in sents])
          for k in ("type", "span_length", "source")}
    dup = set(io.read_json(met / "test_train_duplicates.json")["sent_ids"])
    ids = [s.sent_id for s in sents]
    empty = [i for i, g in enumerate(gold) if all(t == "O" for t in g)]
    io.write_json(met / "errors.json", {
        "categories": cats,
        "boundary_directions": {m: analysis.boundary_directions(gold, p) for m, p in preds.items()},
        **{f"by_{k}": t.to_dict("records") for k, t in by.items()},
        "no_duplicates": {m: analysis.dedup_scores(gold, p, ids, dup) for m, p in preds.items()},
        "sentences_without_gold_spans": {"n": len(empty), "with_predictions": {
            m: sum(any(t != "O" for t in p[i]) for i in empty) for m, p in preds.items()}},
    })
    analysis.plot_errors_by_type({m: cats[m] for m in PLOTTED}, fig / "errors_by_type.png")
    analysis.plot_f1_by_span_length(by["span_length"][by["span_length"]["method"].isin(PLOTTED)],
                                    fig / "f1_by_span_length.png")

    qual = met / "qualitative.md"
    if not qual.exists():
        shown = {m: preds[m] for m in ("BERT", "JobBERT", "Qwen3-4B (10-shot)")}
        qual.write_text(analysis.qualitative_examples(sents, gold, shown), encoding="utf-8")

    print(scores.round(3).to_string(), "\n")
    print(pairs.round(4).to_string(index=False), "\n")
    for k, t in by.items():
        print(f"by {k}\n{t[t['method'].isin(PLOTTED)].round(3).to_string(index=False)}\n")
    for m, c in cats.items():
        d = analysis.dedup_scores(gold, preds[m], ids, dup)
        print(m, c, f"| strict F1 {score(gold, preds[m])['micro']['f1']:.3f}, without duplicates "
              f"{d['strict']['micro']['f1']:.3f} (n={d['n']})")


if __name__ == "__main__":
    main()
