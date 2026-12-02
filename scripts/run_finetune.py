"""Fine-tuning experiments (run on a GPU, e.g. Colab).

  python scripts/run_finetune.py --model bert    --mode grid    # 3 learning rates
  python scripts/run_finetune.py --model jobbert --mode full    # best lr, keep checkpoint, predict
  python scripts/run_finetune.py --model bert    --mode curve   # learning curve (add --trimmed if short on GPU)
  python scripts/run_finetune.py --dry-run --model bert --mode full   # tiny model + fixture, CPU

All modes resume from what's already in results/.
"""

import argparse
import os
import tempfile
from pathlib import Path

from skillspan_nlp import experiments as ex
from skillspan_nlp import io
from skillspan_nlp.data import load_split

ROOT = Path(__file__).resolve().parents[1]
DRIVE_CKPT = Path("/content/drive/MyDrive/skillspan/checkpoints")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(ex.MODELS), required=True)
    ap.add_argument("--mode", choices=["grid", "full", "curve"], required=True)
    ap.add_argument("--trimmed", action="store_true", help="curve sizes 100/500/1000/4800")
    ap.add_argument("--ckpt-root", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.dry_run:
        tmp = Path(tempfile.mkdtemp())
        os.environ["SKILLSPAN_RESULTS"] = str(tmp / "results")
        ex.MODELS = {k: "hf-internal-testing/tiny-random-bert" for k in ex.MODELS}
        ex.MAX_EPOCHS = 1
        fx = str(ROOT / "tests" / "fixtures" / "mini_skillspan.jsonl")
        train = val = test = load_split("train", path=fx)
        sizes = [3]
        ckpt = tmp / "ckpt"
    else:
        train, val, test = (load_split(s) for s in ("train", "validation", "test"))
        sizes = ex.CURVE_SIZES_TRIMMED if a.trimmed else ex.CURVE_SIZES
        # only the full runs keep their model; grid and curve models are deleted, so they stay local
        on_drive = a.mode == "full" and DRIVE_CKPT.parent.exists()
        ckpt = Path(a.ckpt_root) if a.ckpt_root else (DRIVE_CKPT if on_drive else ROOT / "checkpoints")

    res = io.results_dir() / "metrics"
    grid_path = res / "finetune_grid.json"
    if a.mode == "grid":
        rows = ex.run_grid(a.model, train, val, grid_path, ckpt)
        print(*(f"{r['model']} lr={r['lr']:g} val_f1={r['best_val_f1']:.3f} epoch={r['best_epoch']}" for r in rows), sep="\n")
    else:
        lr = ex.best_lr(grid_path, a.model) if grid_path.exists() else 3e-5
        if not grid_path.exists():
            print("no grid results found; using lr=3e-5")
        if a.mode == "full":
            m = ex.run_full(a.model, lr, train, val, test, ckpt)
            t = m["test"]
            print(f"{a.model} lr={lr:g} test strict F1 {t['strict']['micro']['f1']:.3f} "
                  f"(SKILL {t['strict']['SKILL']['f1']:.3f}, KNOW {t['strict']['KNOW']['f1']:.3f}) "
                  f"partial {t['partial']['micro']['f1']:.3f}")
        else:
            rows = ex.run_curve(a.model, lr, train, val, test, res / "learning_curve.json", ckpt, sizes=sizes)
            print(*(f"{r['model']} n={r['size']} seed={r['seed']} test_f1={r['test_f1_strict']:.3f}" for r in rows), sep="\n")
