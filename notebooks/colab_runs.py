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

REPO_URL = "https://github.com/<your-github-user>/skillspan-nlp"  # set once the repo exists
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
    subprocess.run(["python", *args], check=True)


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

# %%
# Download the results folder as a zip (unzip it over the local project's results/)
from google.colab import files

shutil.make_archive("/content/results", "zip", RESULTS)
files.download("/content/results.zip")
