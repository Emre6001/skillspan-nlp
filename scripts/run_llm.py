"""Prompted-LLM extraction (GPU, vLLM).

  python scripts/run_llm.py --model qwen --split validation --k 5 --sel similar
  python scripts/run_llm.py --model qwen --split test --k 0
  python scripts/run_llm.py --model nuextract --split test --k 5 --sel similar
  python scripts/run_llm.py --model gptoss --split test500 --k 5 --sel similar   # optional
  python scripts/run_llm.py --dry-run --model qwen --split validation --k 2 --sel random

Resumes from results/predictions/{model}_k{k}_{sel}__{split}.jsonl. Few-shot examples come
from train only. Writes scores to results/metrics/llm_runs.json.
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

from skillspan_nlp import io, llm
from skillspan_nlp.data import load_split, subsample
from skillspan_nlp.evaluate import score

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "qwen": dict(model="Qwen/Qwen3-4B-Instruct-2507", build=llm.build_messages, parse=llm.parse_output,
                 engine=dict(guided_json=True, max_tokens=256, max_model_len=4096)),
    "nuextract": dict(model="numind/NuExtract3", build=llm.build_nuextract_messages, parse=llm.parse_nuextract,
                      engine=dict(guided_json=False, max_tokens=256, max_model_len=4096, temperature=0.2,
                                  trust_remote_code=True, chat_template_kwargs=llm.NUEXTRACT_CHAT_KWARGS,
                                  limit_mm_per_prompt={"image": 0, "video": 0})),
    "gptoss": dict(model="openai/gpt-oss-20b", build=llm.build_messages, parse=llm.parse_output,
                   engine=dict(guided_json=False, max_tokens=2048, max_model_len=8192)),
}


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def method_name(model, k, sel):
    return f"{model}_k{k}_{sel if k else 'none'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--split", choices=["validation", "test", "test500"], required=True)
    ap.add_argument("--k", type=int, choices=[0, 5, 10], required=True)
    ap.add_argument("--sel", choices=["random", "similar"], default="random")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = MODELS[a.model]

    if a.dry_run:
        os.environ["SKILLSPAN_RESULTS"] = str(Path(tempfile.mkdtemp()) / "results")
        fx = str(ROOT / "tests" / "fixtures" / "mini_skillspan.jsonl")
        train = sents = load_split("train", path=fx)
        engine = lambda batch: ["[]" if a.model != "nuextract" else '{"skills": [], "knowledge": []}'] * len(batch)  # noqa: E731
    else:
        train = load_split("train")
        sents = subsample(load_split("test"), 500, 42) if a.split == "test500" else load_split(a.split)
        engine = llm.make_vllm_engine(cfg["model"], gpu_memory_utilization=0.85, **cfg["engine"])

    index = None
    if a.k and a.sel == "similar":
        index = (llm.SimIndex([s for s in train if any(t != "O" for t in s.tags)], None, None)
                 if a.dry_run else llm.build_similarity_index(train))
        if a.dry_run:  # no embedding model in dry runs: fall back to random selection
            a.sel = "random"
    examples_fn = lambda s: llm.select_examples(s, train, a.k, a.sel, 42, index)  # noqa: E731

    name = method_name(a.model, a.k, a.sel)
    out = io.results_dir() / "predictions" / f"{name}__{a.split}.jsonl"
    t0 = time.time()
    llm.run_llm(sents, examples_fn, out, engine=engine, build_fn=cfg["build"], parse_fn=cfg["parse"])
    seconds = time.time() - t0

    rows = {r["sent_id"]: r for r in io.read_jsonl(out)}
    preds = [rows[s.sent_id]["tags"] for s in sents]
    gold = [s.tags for s in sents]
    res = {"model": cfg["model"], "k": a.k, "sel": a.sel, "split": a.split, "n": len(sents),
           "strict": score(gold, preds), "partial": score(gold, preds, mode="partial"),
           "parse_ok_rate": sum(r["parse_ok"] for r in rows.values()) / len(rows),
           "hallucinated_spans": sum(r.get("n_halluc", 0) for r in rows.values()),
           "seconds_this_run": seconds, "gpu": gpu_name()}
    mpath = io.results_dir() / "metrics" / "llm_runs.json"
    allm = io.read_json(mpath) if mpath.exists() else {}
    allm[f"{name}__{a.split}"] = res
    io.write_json(mpath, allm)
    print(f"{name} {a.split}: strict F1 {res['strict']['micro']['f1']:.3f} "
          f"(SKILL {res['strict']['SKILL']['f1']:.3f}, KNOW {res['strict']['KNOW']['f1']:.3f}) "
          f"partial {res['partial']['micro']['f1']:.3f} parse_ok {res['parse_ok_rate']:.3f} "
          f"halluc {res['hallucinated_spans']}")


if __name__ == "__main__":
    main()
