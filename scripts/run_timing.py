"""Speed of each method on the same 500 test sentences (seed 42), one method per call.

  python scripts/run_timing.py --method jobbert
  python scripts/run_timing.py --method qwen_k10 --dry-run   # fixture data, fake models

Methods: dictionary, crf, bert, jobbert, gliner, qwen_k0, qwen_k10, nuextract_k10.
Model loading (and fitting, for the dictionary and the CRF) happens before the clock starts and is
stored as load_seconds. Then 20 warm-up sentences, then all 500 timed in one call. Results go to
results/metrics/timing.json, one entry per method. Run every GPU method on the same GPU type.
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

from skillspan_nlp import io, llm
from skillspan_nlp.cost import time_throughput
from skillspan_nlp.data import load_split, subsample
from skillspan_nlp.evaluate import score

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["dictionary", "crf", "bert", "jobbert", "gliner", "qwen_k0", "qwen_k10", "nuextract_k10"]
SAVED = {"dictionary": "dictionary", "crf": "crf", "bert": "bert", "jobbert": "jobbert", "gliner": "gliner",
         "qwen_k0": "qwen_k0_none", "qwen_k10": "qwen_k10_nearest", "nuextract_k10": "nuextract_k10_nearest"}
N_SENTS = 500


def device_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def llm_predictor(model_key: str, k: int, train, dry_run: bool):
    """predict(sents) using the same prompts, examples and decoding as scripts/run_llm.py."""
    from run_llm import MODELS

    cfg = MODELS[model_key]
    if dry_run:
        empty = '{"skills": [], "knowledge": []}' if model_key == "nuextract" else "[]"
        engine = lambda batch: [empty] * len(batch)  # noqa: E731
        index, sel = None, "random"
    else:
        engine = llm.make_vllm_engine(cfg["model"], gpu_memory_utilization=0.85, **cfg["engine"])
        index = llm.build_similarity_index(train) if k else None
        sel = "nearest" if k else "random"
    examples_fn = lambda s: llm.select_examples(s, train, k, sel, 42, index)  # noqa: E731
    tmp = Path(tempfile.mkdtemp())

    def predict(sents):
        out = tmp / f"{time.perf_counter_ns()}.jsonl"  # fresh file: run_llm skips sentences already in it
        llm.run_llm(sents, examples_fn, out, engine=engine, build_fn=cfg["build"], parse_fn=cfg["parse"])
        rows = {r["sent_id"]: r["tags"] for r in io.read_jsonl(out)}
        return [rows[s.sent_id] for s in sents]

    return predict


def make_predictor(method: str, train, dry_run: bool):
    if method == "dictionary":
        from skillspan_nlp.baselines import DictionaryTagger

        return DictionaryTagger().fit(train).predict
    if method == "crf":
        from skillspan_nlp.baselines import CRFTagger

        best = io.read_json(io.results_dir() / "metrics" / "baselines.json")["crf"]["best"]
        return CRFTagger(best["c1"], best["c2"]).fit(train).predict
    if method in ("bert", "jobbert"):
        if dry_run:
            return lambda sents: [["O"] * len(s.tokens) for s in sents]
        from skillspan_nlp.finetune import load_tagger

        ckpt = Path(os.environ.get("SKILLSPAN_CHECKPOINTS", io.results_dir().parent / "checkpoints"))
        return load_tagger(str(ckpt / f"{method}_best"))
    if method == "gliner":
        if dry_run:
            return lambda sents: [["O"] * len(s.tokens) for s in sents]
        from run_gliner import LABELS, PHRASINGS

        from skillspan_nlp.gliner_tagger import GlinerTagger

        best = io.read_json(io.results_dir() / "metrics" / "gliner_sweep.json")["best"]
        tagger = GlinerTagger(LABELS, best["threshold"], descriptions=PHRASINGS[best["phrasing"]])
        import torch

        if torch.cuda.is_available():
            tagger.model.to("cuda")
        return tagger.predict
    model_key, k = method.rsplit("_k", 1)
    return llm_predictor(model_key, int(k), train, dry_run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.dry_run:
        os.environ["SKILLSPAN_RESULTS"] = str(Path(tempfile.mkdtemp()) / "results")
        fx = str(ROOT / "tests" / "fixtures" / "mini_skillspan.jsonl")
        train = sents = load_split("train", path=fx)
        io.write_json(io.results_dir() / "metrics" / "baselines.json", {"crf": {"best": {"c1": 0.1, "c2": 0.1}}})
    else:
        train = load_split("train")
        sents = subsample(load_split("test"), N_SENTS, 42)

    t0 = time.perf_counter()
    predict = make_predictor(a.method, train, a.dry_run)
    load_seconds = time.perf_counter() - t0

    preds = []
    res = time_throughput(lambda b: preds.append(predict(b)) or preds[-1], sents, warmup=min(20, len(sents)))
    device = "cpu" if a.method in ("dictionary", "crf") else device_name()  # these never use the GPU
    res.update(method=a.method, device=device, load_seconds=load_seconds,
               strict_f1_subset=score([s.tags for s in sents], preds[-1])["micro"]["f1"])

    saved = io.results_dir() / "predictions" / f"{SAVED[a.method]}__test.jsonl"
    if saved.exists():  # same tags as the full test run? (GPU batching can change a few)
        rows = {r["sent_id"]: r["tags"] for r in io.read_jsonl(saved)}
        res["same_as_saved"] = sum(rows.get(s.sent_id) == p for s, p in zip(sents, preds[-1])) / len(sents)

    path = io.results_dir() / "metrics" / "timing.json"
    allt = io.read_json(path) if path.exists() else {}
    allt[a.method] = res
    io.write_json(path, allt)
    print(f"{a.method}: {res['sent_per_s']:.1f} sentences/s on {res['device']} "
          f"({res['seconds']:.1f} s for {res['n']}, load {load_seconds:.0f} s), "
          f"subset strict F1 {res['strict_f1_subset']:.3f}, same as saved {res.get('same_as_saved', 'n/a')}")


if __name__ == "__main__":
    main()
