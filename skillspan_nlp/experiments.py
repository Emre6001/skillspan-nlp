"""Experiment drivers for fine-tuning: grid search, full runs, learning curve.

Every driver is resumable: it reads its results file first and skips work already done,
so a Colab session that dies mid-run can simply be restarted.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from . import io
from .data import Sentence, subsample
from .evaluate import score
from .finetune import predict_tagger, train_tagger

MODELS = {"bert": "google-bert/bert-base-cased", "jobbert": "jjzha/jobbert-base-cased"}
GRID_LRS = [2e-5, 3e-5, 5e-5]
MAX_EPOCHS = 5
FULL_SEED = 42
CURVE_SIZES = [100, 250, 500, 1000, 2000, 4800]
CURVE_SIZES_TRIMMED = [100, 500, 1000, 4800]
SMALL_SEEDS = [13, 42, 2027]
SMALL_MAX = 500
CURVE_MIN_STEPS = 300  # lengthens sizes 100/250/500 only (5 epochs there is 35/80/160 steps)


def _gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def _load_rows(path) -> list[dict]:
    return io.read_json(path) if Path(path).exists() else []


def run_grid(model_key: str, train: list[Sentence], val: list[Sentence], json_path, ckpt_root,
             train_fn=train_tagger) -> list[dict]:
    """Train each learning rate in GRID_LRS; returns this model's rows (old + new)."""
    rows = _load_rows(json_path)
    done = {r["lr"] for r in rows if r["model"] == model_key}
    for lr in GRID_LRS:
        if lr in done:
            continue
        out_dir = Path(ckpt_root) / f"grid_{model_key}_{lr:g}"
        r = train_fn(MODELS[model_key], train, val, lr, MAX_EPOCHS, FULL_SEED, str(out_dir))
        rows.append({"model": model_key, "lr": lr, "best_val_f1": r["best_val_f1"],
                     "best_epoch": r["best_epoch"], "train_seconds": r["train_seconds"]})
        io.write_json(json_path, rows)
        shutil.rmtree(out_dir, ignore_errors=True)  # grid checkpoints are not kept
    return [r for r in rows if r["model"] == model_key]


def best_lr(json_path, model_key: str) -> float:
    rows = [r for r in _load_rows(json_path) if r["model"] == model_key]
    return max(rows, key=lambda r: r["best_val_f1"])["lr"]


def _evaluate(sents, preds) -> dict:
    gold = [s.tags for s in sents]
    return {"strict": score(gold, preds), "partial": score(gold, preds, mode="partial")}


def run_full(model_key: str, lr: float, train, val, test, ckpt_root,
             train_fn=train_tagger, predict_fn=predict_tagger) -> dict:
    """Retrain with the chosen lr, keep the checkpoint, write val/test predictions + metrics."""
    out_dir = Path(ckpt_root) / f"{model_key}_best"
    r = train_fn(MODELS[model_key], train, val, lr, MAX_EPOCHS, FULL_SEED, str(out_dir))
    metrics = {"lr": lr, "seed": FULL_SEED, "gpu": _gpu_name(), **{k: r[k] for k in ("best_val_f1", "best_epoch", "train_seconds")},
               "checkpoint": str(out_dir)}
    for name, sents in (("validation", val), ("test", test)):
        preds = predict_fn(str(out_dir), sents)
        io.write_jsonl(io.results_dir() / "predictions" / f"{model_key}__{name}.jsonl",
                       [{"sent_id": s.sent_id, "tags": p} for s, p in zip(sents, preds)])
        metrics[name] = _evaluate(sents, preds)
    path = io.results_dir() / "metrics" / "finetune_full.json"
    allm = io.read_json(path) if path.exists() else {}
    allm[model_key] = metrics
    io.write_json(path, allm)
    return metrics


def curve_jobs(sizes: list[int]) -> list[tuple[int, int]]:
    """(size, seed) pairs: 3 seeds up to SMALL_MAX sentences, one seed above."""
    return [(n, s) for n in sizes for s in (SMALL_SEEDS if n <= SMALL_MAX else [FULL_SEED])]


def run_curve(model_key: str, lr: float, train, val, test, json_path, ckpt_root,
              sizes: list[int] = CURVE_SIZES, train_fn=train_tagger, predict_fn=predict_tagger) -> list[dict]:
    """Learning curve: train on seeded subsets, evaluate on test. Same subsets for every model."""
    rows = _load_rows(json_path)
    done = {(r["model"], r["size"], r["seed"]) for r in rows}
    for size, seed in curve_jobs(sizes):
        if (model_key, size, seed) in done:
            continue
        out_dir = Path(ckpt_root) / f"curve_{model_key}_{size}_{seed}"
        r = train_fn(MODELS[model_key], subsample(train, size, seed), val, lr, MAX_EPOCHS, seed, str(out_dir),
                     min_steps=CURVE_MIN_STEPS)
        m = _evaluate(test, predict_fn(str(out_dir), test))
        rows.append({"model": model_key, "size": size, "seed": seed, "lr": lr, "min_steps": CURVE_MIN_STEPS,
                     "val_f1": r["best_val_f1"], "train_seconds": r["train_seconds"],
                     "test_f1_strict": m["strict"]["micro"]["f1"],
                     "test_f1_partial": m["partial"]["micro"]["f1"]})
        io.write_json(json_path, rows)
        shutil.rmtree(out_dir, ignore_errors=True)
    return [r for r in rows if r["model"] == model_key]
