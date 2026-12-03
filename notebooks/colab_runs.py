# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # SkillSpan: GPU runs (Colab)
#
# Runtime → Change runtime type → **GPU** (T4 is fine for fine-tuning; L4/A100 for the LLMs).
#
# Results are written to **Google Drive** (`MyDrive/skillspan/results`), so if the session
# dies you just run the cells again: every run skips what's already finished.
# At the end, download the `results` folder (last cell) into the local project folder.

# %%
# 1. Drive + code
from google.colab import drive

drive.mount("/content/drive")

import os
import subprocess

REPO_URL = "https://github.com/Emre6001/skillspan-nlp"  # set once the repo exists
BRANCH = "build/skillspan"
CODE = "/content/skillspan-nlp"

token = None
try:  # private repo: add a GitHub token as a Colab secret named GH_TOKEN (key icon, left bar)
    from google.colab import userdata

    token = userdata.get("GH_TOKEN")
except Exception:
    pass
url = REPO_URL.replace("https://", f"https://{token}@") if token else REPO_URL

if os.path.exists(CODE):
    subprocess.run(["git", "-C", CODE, "pull", "-q"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "-b", BRANCH, url, CODE], check=True)
os.chdir(CODE)
subprocess.run(["pip", "install", "-q", "-e", "."], check=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

# %%
# 2. Results live on Drive (seeded once with the results already in the repo)
import shutil

RESULTS = "/content/drive/MyDrive/skillspan/results"
if not os.path.exists(RESULTS):
    shutil.copytree(f"{CODE}/results", RESULTS)
os.environ["SKILLSPAN_RESULTS"] = RESULTS


def run(*args):
    """Run a script and show its output live (errors included)."""
    p = subprocess.Popen(["python", "-u", *args], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"{args[0]} failed, see the output above")


# %%
# Check: GPU type, code version, nothing left running, files on Drive
!nvidia-smi --query-gpu=name --format=csv,noheader
!git -C /content/skillspan-nlp log --oneline -1
!pgrep -af run_ || echo "nothing running"
!ls -l /content/drive/MyDrive/skillspan/results/metrics /content/drive/MyDrive/skillspan/checkpoints/*_best

# %% [markdown]
# ## Fine-tuning (Task 6): grid search, then the full runs
# About 5–10 min per run on a T4.

# %%
run("scripts/run_finetune.py", "--model", "bert", "--mode", "grid")
run("scripts/run_finetune.py", "--model", "jobbert", "--mode", "grid")

# %%
run("scripts/run_finetune.py", "--model", "bert", "--mode", "full")
run("scripts/run_finetune.py", "--model", "jobbert", "--mode", "full")

# %% [markdown]
# ## Learning curve (Task 7)
# About 16 short runs per model. If GPU quota is tight, set `TRIMMED = True`.

# %%
TRIMMED = False
extra = ["--trimmed"] if TRIMMED else []
run("scripts/run_finetune.py", "--model", "bert", "--mode", "curve", *extra)
run("scripts/run_finetune.py", "--model", "jobbert", "--mode", "curve", *extra)

# %% [markdown]
# ## LLMs (Task 9) — needs an **L4 or A100** runtime (Runtime → Change runtime type)
# Installing vLLM takes a few minutes. After installing, restart the session once if Colab asks.

# %%
subprocess.run(["pip", "install", "-q", "vllm==0.34.0"], check=True)

# %%
# Qwen3-4B validation sweep: zero-shot + {5, 10} examples x {random, similar}
run("scripts/run_llm.py", "--model", "qwen", "--split", "validation", "--k", "0")
for k in ("5", "10"):
    for sel in ("random", "similar"):
        run("scripts/run_llm.py", "--model", "qwen", "--split", "validation", "--k", k, "--sel", sel)

# %%
# Added after the first five validation results (few-shot found skills in sentences without any):
# the 10 most similar training sentences, with no fixed share of examples without skills
run("scripts/run_llm.py", "--model", "qwen", "--split", "validation", "--k", "10", "--sel", "nearest")

# %%
# Pick the best few-shot setting on validation, then run test once (+ zero-shot on test)
import json

runs = json.load(open(f"{RESULTS}/metrics/llm_runs.json"))
fewshot = {k: v for k, v in runs.items() if k.startswith("qwen_k") and "k0_" not in k and k.endswith("__validation")}
best_name = max(fewshot, key=lambda k: fewshot[k]["strict"]["micro"]["f1"])
BEST_K, BEST_SEL = str(fewshot[best_name]["k"]), fewshot[best_name]["sel"]
print("best few-shot setting:", best_name, BEST_K, BEST_SEL)

run("scripts/run_llm.py", "--model", "qwen", "--split", "test", "--k", BEST_K, "--sel", BEST_SEL)
run("scripts/run_llm.py", "--model", "qwen", "--split", "test", "--k", "0")

# %%
# NuExtract3 (extraction specialist): best setting on validation (check), then test
run("scripts/run_llm.py", "--model", "nuextract", "--split", "validation", "--k", BEST_K, "--sel", BEST_SEL)
run("scripts/run_llm.py", "--model", "nuextract", "--split", "test", "--k", BEST_K, "--sel", BEST_SEL)

# %%
# Optional (A100, only if ahead of schedule): gpt-oss-20b on 500 test sentences
RUN_GPTOSS = False
if RUN_GPTOSS:
    run("scripts/run_llm.py", "--model", "gptoss", "--split", "test500", "--k", BEST_K, "--sel", BEST_SEL)

# %% [markdown]
# ## Speed (Task 10) — on an **L4**, like the LLM runs
# Every method labels the same 500 test sentences; model loading is not timed. Needs the vLLM
# install cell above. About 15–20 minutes. If the session dies, run the cell again: methods
# already in `timing.json` are skipped. Also note the **compute units per hour** that Colab shows
# for this runtime (RAM/disk panel, top right).

# %%
subprocess.run(["pip", "install", "-q", "gliner2==2.2.0"], check=True)  # GLiNER2 is not on Colab by default

# %%
import json

TIMING = f"{RESULTS}/metrics/timing.json"
for m in ("dictionary", "crf", "bert", "jobbert", "gliner", "qwen_k0", "qwen_k10", "nuextract_k10"):
    done = json.load(open(TIMING)) if os.path.exists(TIMING) else {}
    if m in done:
        print(m, "already timed, skipped")
        continue
    run("scripts/run_timing.py", "--method", m)

# %%
# Download the results folder as a zip (unzip it over the local project's results/)
from google.colab import files

shutil.make_archive("/content/results", "zip", RESULTS)
files.download("/content/results.zip")
