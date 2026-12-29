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
# # Skill Extraction from Job Ads: Fine-tune a Small Model or Prompt an LLM?
#
# **Course:** Natural Language Processing 2025-26, Università di Milano-Bicocca
#
# **Task:** extract *skills* (e.g. "communicate efficiently with people") and *knowledge*
# (e.g. "node.js") from English job-ad sentences, framed as BIO sequence labelling, on the
# **SkillSpan** dataset (Zhang et al., NAACL 2022, CC-BY-4.0).
#
# **Research questions**
# 1. Does a fine-tuned small encoder (BERT, JobBERT) beat prompted LLMs, for Skill and Knowledge spans?
# 2. How much labelled data does fine-tuning need to beat the LLM? (learning curve)
# 3. Does domain-adaptive pretraining (JobBERT vs BERT) help, especially with little data?
# 4. What errors does each approach make, and what does each cost to run?
#
# This notebook presents and analyses the results saved in `results/`. They are produced by the
# code in this repository: `skillspan_nlp/` (the methods) and `scripts/` (one script per
# experiment). The GPU runs (fine-tuning, learning curve, LLMs, timing) are in
# `notebooks/Colab_Runs.ipynb`; each section below names the script that computed it.

# %% [markdown]
# ## 0. Setup

# %%
import os
import subprocess
import sys

REPO_URL = "https://github.com/Emre6001/skillspan-nlp"

if "google.colab" in sys.modules:
    REPO_DIR = "/content/skillspan-nlp"
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "-q", REPO_URL, REPO_DIR], check=True)
    os.chdir(REPO_DIR)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)  # usable at once, without restarting the runtime
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")  # run from the repo root locally

# %%
from IPython.display import Image, Markdown, display

from skillspan_nlp import analysis, io
from skillspan_nlp.data import find_duplicates, load_raw, load_split, merge_tags

RESULTS = io.results_dir()
FIG = RESULTS / "figures"

# %% [markdown]
# ## 1. Task and data
#
# **Source.** The public release of SkillSpan on Hugging Face,
# [`jjzha/skillspan`](https://huggingface.co/datasets/jjzha/skillspan) (Zhang et al., NAACL 2022,
# CC-BY-4.0), loaded with the `datasets` library. We use the authors' official train, validation
# and test splits.

# %%
from datasets import load_dataset

raw = load_dataset("jjzha/skillspan")
print({split: len(rows) for split, rows in raw.items()}, "sentences")

# one raw training sentence: every word has a skill tag and a knowledge tag
row = next(r for r in raw["train"] if "B" in r["tags_skill"] and "B" in r["tags_knowledge"] and len(r["tokens"]) < 20)
for token, skill, knowledge in zip(row["tokens"], row["tags_skill"], row["tags_knowledge"]):
    print(f"{token:<16}{skill:<4}{knowledge}")

# %% [markdown]
# **Preprocessing.** Each sentence has two label layers in the original data (skill, knowledge). We merge them
# into one tag set `O, B-SKILL, I-SKILL, B-KNOW, I-KNOW`. Where a skill and a knowledge span
# overlap, the longer one is kept; the number of spans lost this way is reported below.

# %%
# load_split loads the same data and merges the two label layers (skillspan_nlp/data.py)
splits = {s: load_split(s) for s in ("train", "validation", "test")}
lost = {
    s: sum(merge_tags(list(r["tags_skill"]), list(r["tags_knowledge"]))[1] for r in load_raw(s))
    for s in splits
}

examples = [s for s in splits["train"] if any(t != "O" for t in s.tags)][:8]
display(Markdown("\n".join(f"- {analysis.format_spans(s.tokens, s.tags)}" for s in examples)))

# %% [markdown]
# ## 2. Data exploration

# %%
import pandas as pd

stats = analysis.dataset_stats(splits, lost_spans=lost)
io.write_json(RESULTS / "metrics" / "dataset_stats.json", stats)

table = pd.DataFrame(
    {
        split: {
            "sentences": st["n_sentences"],
            "job ads": st["n_docs"],
            "tokens": st["n_tokens"],
            "sentences with a span": st["n_sentences_with_span"],
            "SKILL spans": st["n_spans"]["SKILL"],
            "KNOW spans": st["n_spans"]["KNOW"],
            "mean SKILL length": round(st["mean_span_len"]["SKILL"], 2),
            "mean KNOW length": round(st["mean_span_len"]["KNOW"], 2),
            "spans lost by merge": st["lost_spans"],
            **{f"source: {k}": v for k, v in sorted(st["sources"].items())},
        }
        for split, st in stats.items()
    }
)
display(table)

# %%
analysis.plot_span_lengths(splits["train"], FIG / "explore_span_lengths.png")
analysis.plot_label_distribution(stats, FIG / "explore_label_distribution.png")
display(Image(str(FIG / "explore_span_lengths.png")))
display(Image(str(FIG / "explore_label_distribution.png")))

# %% [markdown]
# **Leakage check.** Job ads reuse boilerplate, so some test sentences may also appear in
# train. We count them here and later also report test scores with them removed.

# %%
dups = find_duplicates(splits["train"], splits["test"])
dups_with_span = sum(1 for s in splits["test"] if s.sent_id in dups and any(t != "O" for t in s.tags))
io.write_json(RESULTS / "metrics" / "test_train_duplicates.json",
              {"n_duplicates": len(dups), "n_duplicates_with_span": dups_with_span,
               "sent_ids": sorted(dups)})
print(f"{len(dups)} of {len(splits['test'])} test sentences also occur in train "
      f"({dups_with_span} of them contain a span).")

# %% [markdown]
# ## 3. Results
#
# Computed by `scripts/run_baselines.py`, `run_gliner.py`, `run_finetune.py` and `run_llm.py`
# (the last two on a GPU, through `notebooks/Colab_Runs.ipynb`).
#
# F1 on the **test** set (3,569 sentences). *Strict* needs the exact span and type; *partial*
# needs the same type and any overlap. *micro* covers both types together. Settings were
# chosen on validation. Fine-tuned models use one seed.
#
# The LLMs are prompted, not trained. "10-shot" shows the 10 most similar *training* sentences in
# each prompt, so it does use the labelled data. This selection (`nearest`) was added after the
# first five Qwen settings had been compared on validation. NuExtract3 was run only with the
# setting that was best for Qwen. Answers that could not be parsed count as empty.

# %%
base = io.read_json(RESULTS / "metrics" / "baselines.json")
tuned = io.read_json(RESULTS / "metrics" / "finetune_full.json")
llm_runs = io.read_json(RESULTS / "metrics" / "llm_runs.json")
methods = {
    "Dictionary": base["dictionary"]["test"],
    "GLiNER2.5 (zero-shot)": io.read_json(RESULTS / "metrics" / "gliner_sweep.json")["test"],
    "CRF": base["crf"]["test"],
    "BERT (fine-tuned)": tuned["bert"]["test"],
    "JobBERT (fine-tuned)": tuned["jobbert"]["test"],
    "Qwen3-4B (0-shot)": llm_runs["qwen_k0_none__test"],
    "Qwen3-4B (10-shot)": llm_runs["qwen_k10_nearest__test"],
    "NuExtract3 (10-shot)": llm_runs["nuextract_k10_nearest__test"],
}
display(analysis.results_table(methods).round(3))

# %% [markdown]
# **Check: the scores recomputed here.** The experiments ran separately (the GPU ones on Colab), but
# every test prediction is saved in `results/predictions/`. This cell scores those predictions
# against the gold labels again, on the CPU, and compares the result with the table above.

# %%
from skillspan_nlp.evaluate import score

PREDICTION_FILES = {
    "Dictionary": "dictionary", "GLiNER2.5 (zero-shot)": "gliner", "CRF": "crf",
    "BERT (fine-tuned)": "bert", "JobBERT (fine-tuned)": "jobbert",
    "Qwen3-4B (0-shot)": "qwen_k0_none", "Qwen3-4B (10-shot)": "qwen_k10_nearest",
    "NuExtract3 (10-shot)": "nuextract_k10_nearest",
}
gold = [s.tags for s in splits["test"]]
rows = []
for name, file in PREDICTION_FILES.items():
    saved = {r["sent_id"]: r["tags"] for r in io.read_jsonl(RESULTS / "predictions" / f"{file}__test.jsonl")}
    pred = [saved[s.sent_id] for s in splits["test"]]
    row = {"method": name}
    for mode in ("strict", "partial"):
        f1 = score(gold, pred, mode)["micro"]["f1"]
        assert abs(f1 - methods[name][mode]["micro"]["f1"]) < 1e-9, f"{name}: {mode} F1 differs from the table"
        row[f"{mode} F1 (recomputed)"] = round(f1, 3)
    rows.append(row | {"same as table": True})
display(pd.DataFrame(rows).set_index("method"))

# %% [markdown]
# **Learning curve.** Test strict F1 against the number of labelled training sentences: mean
# of three seeds up to 500 sentences, one seed above. Grey lines: the prompted LLMs. The 10-shot
# lines pick their examples from all 4,800 training sentences; only the 0-shot line uses no labels.

# %%
curve = io.read_json(RESULTS / "metrics" / "learning_curve.json")
display(analysis.learning_curve_table(curve).round(3))
llm_lines = {m: methods[m]["strict"]["micro"]["f1"]
             for m in ("Qwen3-4B (10-shot)", "NuExtract3 (10-shot)", "Qwen3-4B (0-shot)")}
analysis.plot_learning_curve(curve, llm_lines, FIG / "learning_curve.png")
display(Image(str(FIG / "learning_curve.png")))

# %% [markdown]
# ## 4. Significance and error analysis
#
# **Significance.** Paired bootstrap over the 65 test job ads (1,000 resamples, seed 42), strict
# micro F1 with 95% confidence intervals. We resample ads, not sentences, because sentences of
# one ad are not independent. The p-values are two-sided; with 1,000 resamples the
# smallest one we can measure is 0.002, shown as "< 0.002". With one training seed per model, this
# covers variation in the test set, not in training.
#
# The numbers come from `scripts/run_analysis.py` (CPU only).

# %%
import pandas as pd

sig = io.read_json(RESULTS / "metrics" / "significance.json")
display(pd.DataFrame(sig["scores"]).T.round(3))
pairs = pd.DataFrame(sig["pairs"]).round(3)
pairs["p_value"] = [f"{p:.3f}" if p > 0 else "< 0.002" for p in pairs["p_value"]]
display(pairs)

# %% [markdown]
# **Error categories.** *boundary*: right type, wrong limits. *wrong type*: overlaps only a span
# of the other type. *missed*: no prediction touches the gold span. *spurious*: touches no gold span.

# %%
err = io.read_json(RESULTS / "metrics" / "errors.json")
cats = pd.DataFrame(err["categories"]).T
cats[["too_short", "too_long", "shifted"]] = pd.DataFrame(err["boundary_directions"]).T
display(cats)
display(Image(str(FIG / "errors_by_type.png")))
display(Image(str(FIG / "f1_by_span_length.png")))
for key in ("by_type", "by_source"):
    display(pd.DataFrame(err[key]).round(3))

# %% [markdown]
# **Predictions on sentences without any gold span** (2,595 test sentences): in how many of them
# does a method still predict something? This is where the 10-shot LLMs lose most precision.

# %%
empty = err["sentences_without_gold_spans"]
display(pd.DataFrame({"sentences with a prediction": empty["with_predictions"]})
        .assign(share=lambda d: (d.iloc[:, 0] / empty["n"]).round(3)))

# %% [markdown]
# **Duplicates.** Strict F1 on all test sentences, and without the 823 that also occur in train
# (ignoring upper/lower case).

# %%
display(pd.DataFrame({m: {"all": sig["scores"][m]["f1"], "without duplicates": d["strict"]["micro"]["f1"]}
                      for m, d in err["no_duplicates"].items()}).T.round(3))

# %% [markdown]
# **Qualitative examples.** 12 random test sentences (seed 42) where at least one of BERT, JobBERT
# and Qwen3-4B (10-shot) differs from gold. Spans are shown in brackets with their type. Comments
# were written by hand after reading each sentence.

# %%
from IPython.display import Markdown

display(Markdown((RESULTS / "metrics" / "qualitative.md").read_text(encoding="utf-8")))

# %% [markdown]
# ## 5. Speed and cost
#
# Computed by `scripts/run_timing.py` (one L4 GPU) and `scripts/run_cost.py`.
#
# Every method labelled the same 500 test sentences (seed 42) on one Colab **L4** GPU; the
# dictionary and the CRF ran on the CPU. Model loading is not timed, and 20 warm-up sentences come
# first. The timed predictions match the saved test predictions (100% for the non-LLM methods,
# 98–99% for the LLMs: GPU batching changes a few answers).
#
# **Cost per 1,000 job ads** = GPU hours × compute units per hour (2.73 for the L4) × price per unit.
# A test ad has 54.9 sentences on average. The price is 11.38 euro per
# 100 units (Pay As You Go, tax included, seen in Portugal on 25 December 2026,
# [source](https://fastero.com/blog/colab-compute-units)). Prices differ by region, so the absolute
# euros are indicative; the **ratios** between methods do not depend on the price. Fine-tuning itself took about 3 minutes per model on a
# T4 (one-off cost, not included).

# %%
cost = io.read_json(RESULTS / "metrics" / "cost.json")
display(pd.DataFrame({
    e["display"]: {"device": "CPU" if e["device"] == "cpu" else "L4", "sentences/s": round(e["sent_per_s"], 1),
                   "minutes per 1k ads": round(e["seconds_per_1k_ads"] / 60, 1),
                   "€ per 1k ads": round(e["cost_per_1k_ads"], 3) if "cost_per_1k_ads" in e else None,
                   "parameters (M)": round(e["params"] / 1e6) if e["params"] else None,
                   "test strict F1": round(e["strict_f1_test"], 3)}
    for e in cost["methods"].values()}).T)
display(Image(str(FIG / "size_cost_f1.png")))

# %% [markdown]
# ## 6. Explainability
#
# **Integrated Gradients** (Captum) on the fine-tuned JobBERT. Question: *why did the model give
# label L to this word?* The target is the score (logit) of the predicted label at the word's first
# sub-token. The baseline replaces every sub-token except [CLS]/[SEP] with [PAD]; 50 interpolation
# steps, doubled when needed until the attributions add up to f(input) − f(baseline) within 5%
# (completeness). Red bars push towards the label, blue bars against it. The five sentences come
# from the qualitative table: three correct predictions and two "errors" where the gold label is
# debatable. Five examples illustrate; they do not prove a general pattern.
#
# Computed by `scripts/run_explain.py` (CPU, needs the JobBERT checkpoint).

# %%
ig = io.read_json(RESULTS / "metrics" / "ig.json")
display(pd.DataFrame([{"sentence": e["sent_id"], "word": e["word"], "predicted": e["label"], "gold": e["gold"],
                       "steps": e["n_steps"], "completeness error": f"{e['relative_completeness_error']:.1%}",
                       "why chosen": e["why"]} for e in ig["examples"]]))
for n in range(1, len(ig["examples"]) + 1):
    display(Image(str(FIG / f"ig_{n}.png")))

# %% [markdown]
# **UMAP of span vectors.** Each point is one gold test span: the mean of JobBERT's last layer over
# its words (12 spans beyond the 128 sub-token limit are left out). Colour = gold type. SKILL and
# KNOW mostly form separate regions, with a mixed border, the same border where the models make
# their wrong-type errors. UMAP distorts distances, so only the rough grouping is meaningful.

# %%
display(Image(str(FIG / "umap_spans.png")))
