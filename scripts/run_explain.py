"""Integrated Gradients on fine-tuned JobBERT for 5 test examples, and a UMAP of span vectors (CPU).

  python scripts/run_explain.py

The JobBERT checkpoint is read from $SKILLSPAN_CHECKPOINTS/jobbert_best (default: checkpoints/ next
to results/). The examples come from the qualitative table: for each, IG explains the label that
JobBERT actually predicted at one word. Writes results/metrics/ig.json and results/figures/ig_*.png,
umap_spans.png.
"""

import os
from pathlib import Path

from skillspan_nlp import explain, io
from skillspan_nlp.data import load_split

MAX_ERROR, MAX_STEPS = 0.05, 800

# (test sent_id, word, why it was chosen)
EXAMPLES = [
    (284, "solve", "correct SKILL: start of a verb phrase"),
    (699, "Assertive", "correct SKILL: a personality trait"),
    (2817, "Excel", "correct KNOW: a tool name"),
    (788, "AWS", "error (borderline gold): AWS is KNOW in 28 of 34 train cases, unlabelled here"),
    (3349, "outgoing", "error (inconsistent gold): trait tagged SKILL, as in 699, but gold is empty"),
]


def main():
    res = io.results_dir()
    ckpt = Path(os.environ.get("SKILLSPAN_CHECKPOINTS", res.parent / "checkpoints")) / "jobbert_best"
    test = {s.sent_id: s for s in load_split("test")}
    pred = {r["sent_id"]: r["tags"] for r in io.read_jsonl(res / "predictions" / "jobbert__test.jsonl")}

    out = []
    for n, (sid, word, why) in enumerate(EXAMPLES, 1):
        s = test[sid]
        i = s.tokens.index(word)
        label = pred[sid][i]
        if label == "O":
            raise ValueError(f"JobBERT predicts O at {word!r} in sentence {sid}: nothing to explain")
        steps = 50
        while True:  # more steps until the attributions add up to f(x) - f(baseline) within 5%
            r = explain.ig_explain(str(ckpt), s.tokens, i, label, n_steps=steps)
            rel = r["completeness_error"] / abs(r["f_input"] - r["f_baseline"])
            if rel <= MAX_ERROR or steps >= MAX_STEPS:
                break
            steps *= 2
        r.update(sent_id=sid, word=word, word_index=i, label=label, gold=s.tags[i], why=why,
                 n_steps=steps, relative_completeness_error=rel)
        out.append(r)
        top = sorted(zip(r["words"], r["scores"]), key=lambda x: -abs(x[1]))[:4]
        explain.plot_attributions(list(zip(r["words"], r["scores"])),
                                  f"{n}. {label} at \"{word}\" (gold {s.tags[i]})", res / "figures" / f"ig_{n}.png",
                                  highlight=i)
        print(f"{n}. sent {sid} {label} at {word!r} (gold {s.tags[i]}): logit {r['f_input']:.2f} vs baseline "
              f"{r['f_baseline']:.2f}, {steps} steps, completeness error {rel:.1%}; "
              f"top words {[(w, round(v, 2)) for w, v in top]}")
    io.write_json(res / "metrics" / "ig.json", {"model": "jobbert_best", "baseline": "[PAD]", "max_completeness_error": MAX_ERROR,
                                                "examples": out})

    X, labels = explain.span_embeddings(str(ckpt), load_split("test"))
    explain.plot_umap(X, labels, res / "figures" / "umap_spans.png")
    print(f"UMAP of {len(labels)} test gold spans written")


if __name__ == "__main__":
    main()
