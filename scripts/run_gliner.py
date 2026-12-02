"""GLiNER2.5 zero-shot: sweep label phrasing x threshold on validation, then best on test.

Runs on CPU (slow-ish) or GPU. Writes results/predictions/gliner__{validation,test}.jsonl
and results/metrics/gliner_sweep.json.
"""

from skillspan_nlp import io
from skillspan_nlp.data import load_split
from skillspan_nlp.evaluate import score
from skillspan_nlp.gliner_tagger import GlinerTagger

LABELS = {"SKILL": "skill", "KNOW": "knowledge"}
PHRASINGS = {
    "names": None,
    "descriptions": {
        "SKILL": "an ability, competence or task a person can perform, often a verb phrase or soft skill",
        "KNOW": "a tool, technology, programming language, framework, field, domain or certification",
    },
}
THRESHOLDS = [0.3, 0.5, 0.7]


def main():
    val, test = load_split("validation"), load_split("test")
    gold = [s.tags for s in val]
    rows, cache = [], {}
    for pname, desc in PHRASINGS.items():
        tagger = GlinerTagger(LABELS, min(THRESHOLDS), descriptions=desc)
        cands = tagger.candidates(val)
        for th in THRESHOLDS:
            preds = [GlinerTagger.select(c, len(s.tokens), th) for s, c in zip(val, cands)]
            f1 = score(gold, preds)["micro"]["f1"]
            rows.append({"phrasing": pname, "threshold": th, "val_f1": f1})
            cache[(pname, th)] = preds
            print(f"{pname:12s} th={th} val strict F1 {f1:.3f}")
    best = max(rows, key=lambda r: r["val_f1"])
    io.write_jsonl(io.results_dir() / "predictions" / "gliner__validation.jsonl",
                   [{"sent_id": s.sent_id, "tags": p} for s, p in zip(val, cache[(best["phrasing"], best["threshold"])])])

    tagger = GlinerTagger(LABELS, best["threshold"], descriptions=PHRASINGS[best["phrasing"]])
    preds = tagger.predict(test)
    io.write_jsonl(io.results_dir() / "predictions" / "gliner__test.jsonl",
                   [{"sent_id": s.sent_id, "tags": p} for s, p in zip(test, preds)])
    g = [s.tags for s in test]
    res = {"strict": score(g, preds), "partial": score(g, preds, mode="partial")}
    io.write_json(io.results_dir() / "metrics" / "gliner_sweep.json", {"sweep": rows, "best": best, "test": res})
    print(f"best {best} -> test strict F1 {res['strict']['micro']['f1']:.3f} partial {res['partial']['micro']['f1']:.3f}")


if __name__ == "__main__":
    main()
