"""Convert notebooks/main.py (Jupytext percent format) into the graded .ipynb."""

from pathlib import Path

import jupytext

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "main.py"
OUT = ROOT / "notebooks" / "SkillSpan_FineTune_vs_LLM.ipynb"

if __name__ == "__main__":
    nb = jupytext.read(SRC)
    jupytext.write(nb, OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")
