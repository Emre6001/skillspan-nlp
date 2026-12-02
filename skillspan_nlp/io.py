"""Small helpers for reading and writing results (JSON / JSONL) under results/."""

from __future__ import annotations

import json
import os
from pathlib import Path


def results_dir() -> Path:
    """results/ at the repo root, or $SKILLSPAN_RESULTS if set (e.g. a Drive folder)."""
    env = os.environ.get("SKILLSPAN_RESULTS")
    return Path(env) if env else Path(__file__).resolve().parents[1] / "results"


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row) -> None:
    """Append one row and flush, so a crashed run keeps everything written so far."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_ids(path) -> set[int]:
    """sent_ids already present in a prediction file (used to resume runs)."""
    return {r["sent_id"] for r in read_jsonl(path)}
