"""Run the dictionary and CRF baselines: tune CRF on validation, predict validation + test.

Writes results/predictions/{dictionary,crf}__{validation,test}.jsonl and
results/metrics/baselines.json. CPU only; takes a few minutes.
"""

import time

from skillspan_nlp import io
from skillspan_nlp.baselines import CRFTagger, DictionaryTagger, tune_crf
from skillspan_nlp.data import load_split
from skillspan_nlp.evaluate import score

GRID = {"c1": [0.01, 0.1, 0.5], "c2": [0.01, 0.1, 0.5]}


def save_preds(method, split, sents, preds):
    io.write_jsonl(io.results_dir() / "predictions" / f"{method}__{split}.jsonl",
                   [{"sent_id": s.sent_id, "tags": p} for s, p in zip(sents, preds)])


def evaluate(sents, preds):
    gold = [s.tags for s in sents]
    return {"strict": score(gold, preds), "partial": score(gold, preds, mode="partial")}


if __name__ == "__main__":
    train, val, test = (load_split(s) for s in ("train", "validation", "test"))
    out = {}

    dic = DictionaryTagger().fit(train)
    out["dictionary"] = {}
    for name, sents in (("validation", val), ("test", test)):
        preds = dic.predict(sents)
        save_preds("dictionary", name, sents, preds)
        out["dictionary"][name] = evaluate(sents, preds)

    t0 = time.time()
    best, rows = tune_crf(train, val, GRID)
    print(f"CRF grid done in {time.time() - t0:.0f}s, best {best}")
    crf = CRFTagger(best["c1"], best["c2"]).fit(train)
    out["crf"] = {"grid": rows, "best": best}
    for name, sents in (("validation", val), ("test", test)):
        preds = crf.predict(sents)
        save_preds("crf", name, sents, preds)
        out["crf"][name] = evaluate(sents, preds)

    io.write_json(io.results_dir() / "metrics" / "baselines.json", out)
    for m in ("dictionary", "crf"):
        t = out[m]["test"]
        print(f"{m:10s} test strict F1 {t['strict']['micro']['f1']:.3f} "
              f"(SKILL {t['strict']['SKILL']['f1']:.3f}, KNOW {t['strict']['KNOW']['f1']:.3f}) "
              f"partial F1 {t['partial']['micro']['f1']:.3f}")
