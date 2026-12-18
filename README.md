# Skill Extraction from Job Ads: Fine-Tune a Small Model or Prompt an LLM?

Which skills does a job ad ask for? This project extracts **skills** ("solve technical challenges
independently") and **knowledge** ("Excel", "AWS") from English job ads, and compares the two ways
teams solve such tasks today: **fine-tuning a small encoder** on labelled data, or **prompting a
large language model** with a few examples.

Eight methods are evaluated on the expert-annotated [SkillSpan](https://huggingface.co/datasets/jjzha/skillspan)
dataset, from a dictionary baseline to two 4B-parameter LLMs, with significance tests, a learning
curve, error analysis, explanations and a speed/cost comparison.

📄 [Report (PDF)](report/report_acl.pdf) · 🖥️ [Slides (PDF)](slides/SkillSpan_Slides.pdf) ·
📓 [Notebook](notebooks/SkillSpan_FineTune_vs_LLM.ipynb)

## Key findings

- **Fine-tuned JobBERT is the best method** (strict span F1 **.590**), significantly ahead of the best
  prompted LLM, Qwen3-4B with 10 examples (**.511**; +.078, 95% CI [.052, .107]).
- **The LLM is the better start only with no labelled data:** JobBERT passes the 10-shot LLM after
  1,000–2,000 labelled sentences (roughly 30–60 job ads).
- **The LLMs' main error is over-extraction:** they tag skill-like phrases in sentences about the
  company or its benefits, producing 2.6–3.2× more spurious spans than JobBERT.
- **For prompting, *which* examples matter more than which model:** retrieving the most similar
  training sentences as examples beat random ones, and the extraction-specialised NuExtract3 did not
  beat the general Qwen3-4B.
- **The encoder is 87× faster** on the same GPU: about 1 minute per 1,000 ads instead of 2 hours.

![F1 vs model size and cost](results/figures/size_cost_f1.png)

## Results

Test set (3,569 sentences, 65 job ads). Strict F1 needs the exact span and type; partial F1 accepts
any overlap of the right type. Confidence intervals: paired bootstrap over job ads.

| Method | Approach | Strict F1 [95% CI] | Partial F1 | Sentences/s (L4) |
|---|---|---|---|---|
| **JobBERT** | fine-tuned, 108M | **.590** [.560, .617] | **.780** | 685 |
| BERT | fine-tuned, 108M | .561 [.527, .593] | .756 | 695 |
| Qwen3-4B, 10-shot | prompted general LLM | .511 [.471, .548] | .662 | 7.9 |
| NuExtract3, 10-shot | prompted extraction LLM | .499 [.464, .531] | .639 | 6.6 |
| Qwen3-4B, 0-shot | prompted general LLM | .406 [.360, .450] | .575 | 30.2 |
| CRF | classical baseline | .381 [.343, .419] | .571 | 543 (CPU) |
| Dictionary | lexical baseline | .184 [.155, .214] | .298 | 28,907 (CPU) |
| GLiNER2.5 | zero-shot, 194M | .167 [.150, .187] | .302 | 233 |

All settings (learning rates, epochs, prompts, few-shot strategy) were chosen on the validation set;
the test set was used once per final method.

## What's in the analysis

- **Learning curve:** BERT and JobBERT trained on 100–4,800 sentences against the LLMs.
- **Error analysis:** every prediction classified as correct, boundary, wrong type, spurious or missed;
  F1 by span length, type and source; a train/test duplicate check.
- **Qualitative study:** twelve test sentences compared by hand across models.
- **Explainability:** Integrated Gradients on JobBERT (which words drive a label) and a UMAP of its
  span representations.
- **Speed and cost:** throughput on one NVIDIA L4 and cost per 1,000 job ads.

## Repository structure

```
skillspan_nlp/      the methods: data loading, baselines, fine-tuning, LLM prompting,
                    evaluation, analysis, explainability, timing
scripts/            one script per experiment (run_baselines.py, run_finetune.py, run_llm.py, ...)
notebooks/          SkillSpan_FineTune_vs_LLM.ipynb  results and analysis (main notebook)
                    Colab_Runs.ipynb                 the GPU runs (fine-tuning, LLMs, timing)
results/            metrics (JSON), predictions (JSONL) and figures
report/             report (LaTeX source and PDF, ACL format)
slides/             presentation (PPTX, PDF) and the script that builds it
tests/              unit tests (pytest)
```

## How to run

**Read the results:** open the [main notebook](notebooks/SkillSpan_FineTune_vs_LLM.ipynb). It loads the
saved results, so it runs on a CPU in a few minutes, locally or on Colab.

**Reproduce the experiments:**

```bash
git clone https://github.com/Emre6001/skillspan-nlp
cd skillspan-nlp
pip install -e ".[dev,explain]"          # add ,llm,gliner for the GPU experiments
python -m spacy download en_core_web_sm  # POS tags for the CRF
python scripts/run_baselines.py          # dictionary and CRF (CPU)
python -m pytest tests -q                # unit tests
```

Fine-tuning, the LLM runs and the timing need a GPU; `notebooks/Colab_Runs.ipynb` runs them on Colab
(T4 for fine-tuning, L4 for the LLMs with vLLM). Python 3.11 or newer. The dataset is downloaded from
Hugging Face (`jjzha/skillspan`) on first use.

## Models and data

- **Data:** SkillSpan (Zhang et al., NAACL 2022), `jjzha/skillspan` on Hugging Face, CC-BY-4.0.
  Official train/validation/test splits.
- **Fine-tuned:** [`google-bert/bert-base-cased`](https://huggingface.co/google-bert/bert-base-cased),
  [`jjzha/jobbert-base-cased`](https://huggingface.co/jjzha/jobbert-base-cased)
- **Zero-shot:** [`fastino/gliner2.5-base-v1`](https://huggingface.co/fastino/gliner2.5-base-v1)
- **Prompted LLMs:** [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
  [`numind/NuExtract3`](https://huggingface.co/numind/NuExtract3)
- **Example retrieval:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Limitations

The LLM prompt did not state SkillSpan's rule that only what is asked of the candidate is labelled,
which likely explains part of the LLMs' precision gap. LLM outputs are matched to the text exactly,
which penalises attached punctuation. Full-data models and learning-curve sizes above 500 sentences
use one seed. The explanations are five hand-picked examples. Details are in the report.

## Citation and licence

Code: [MIT](LICENSE). This project was built for the Natural Language Processing course (2025–26).
If you use the dataset, please cite:

> Mike Zhang, Kristian Nørgaard Jensen, Sif Sonniks and Barbara Plank. 2022.
> *SkillSpan: Hard and Soft Skill Extraction from English Job Postings.* NAACL 2022.
