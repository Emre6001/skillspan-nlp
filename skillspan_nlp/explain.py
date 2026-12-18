"""Explaining the fine-tuned tagger: Integrated Gradients per word, and a UMAP of span vectors.

IG question: "why did the model give label L to word i?" The target is the raw score (logit) of
L at the word's first sub-token. The baseline keeps [CLS]/[SEP] and replaces every other sub-token
with [PAD]. Attributions are computed on the embedding layer and summed per word.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import Sentence, spans_from_bio
from .finetune import MAX_LENGTH


@lru_cache(maxsize=2)
def _load(model_dir: str):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
    return tok, model


def ig_explain(model_dir: str, tokens: list[str], word_index: int, target_label: str, n_steps: int = 50) -> dict:
    """Word attributions for `target_label` at `tokens[word_index]`, plus the numbers needed for
    the completeness check: sum of all attributions should equal f_input - f_baseline."""
    import torch
    from captum.attr import LayerIntegratedGradients

    tok, model = _load(str(model_dir))
    label2id = model.config.label2id
    if target_label not in label2id:
        raise ValueError(f"unknown label {target_label!r}, expected one of {list(label2id)}")
    label = label2id[target_label]

    enc = tok(tokens, is_split_into_words=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    word_ids = enc.word_ids(0)
    if word_index not in word_ids:
        raise ValueError(f"word {word_index} is beyond the {MAX_LENGTH} sub-token limit")
    pos = word_ids.index(word_index)  # first sub-token, the one the tagger predicts from
    ids, mask = enc["input_ids"], enc["attention_mask"]
    special = torch.tensor([w is None for w in word_ids])
    base = torch.where(special, ids, torch.full_like(ids, tok.pad_token_id))

    def forward(input_ids, attention_mask):
        return model(input_ids=input_ids, attention_mask=attention_mask).logits[:, pos, label]

    lig = LayerIntegratedGradients(forward, model.base_model.embeddings)
    attr, delta = lig.attribute(ids, baselines=base, additional_forward_args=(mask,), n_steps=n_steps,
                                return_convergence_delta=True)
    per_token = attr.sum(-1)[0].detach().numpy()
    scores = np.zeros(len(tokens))
    for t, w in enumerate(word_ids):
        if w is not None:
            scores[w] += per_token[t]  # sub-token scores summed per word
    with torch.no_grad():
        f_in, f_base = float(forward(ids, mask)), float(forward(base, mask))
    return {"words": list(tokens), "scores": [float(s) for s in scores],
            "special_tokens": float(per_token[special.numpy()].sum()),
            "f_input": f_in, "f_baseline": f_base, "completeness_error": abs(float(delta))}


def ig_attributions(model_dir: str, tokens: list[str], word_index: int, target_label: str,
                    n_steps: int = 50) -> list[tuple[str, float]]:
    """One IG score per word (sum of its sub-token attributions)."""
    r = ig_explain(model_dir, tokens, word_index, target_label, n_steps)
    return list(zip(r["words"], r["scores"]))


def plot_attributions(attrs: list[tuple[str, float]], title: str, path, highlight: int | None = None) -> None:
    """Bar per word: red pushes towards the label, blue against it. The explained word is bold."""
    words, scores = zip(*attrs)
    fig, ax = plt.subplots(figsize=(max(5.0, 0.55 * len(words) + 1.5), 3.2))
    ax.bar(range(len(words)), scores, color=["#d62728" if s > 0 else "#1f77b4" for s in scores])
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(range(len(words)), words, rotation=45, ha="right", fontsize=9)
    if highlight is not None:
        ax.get_xticklabels()[highlight].set_fontweight("bold")
    ax.set_ylabel("attribution (logit units)")
    ax.set_title(title, fontsize=10)
    _save(fig, path)


def span_embeddings(model_dir: str, sents: list[Sentence], batch_size: int = 32) -> tuple[np.ndarray, list[str]]:
    """One vector per gold span: mean of the last hidden layer over the first sub-tokens of its words."""
    import torch

    tok, model = _load(str(model_dir))
    vecs, labels = [], []
    for b in range(0, len(sents), batch_size):
        batch = [s for s in sents[b:b + batch_size]]
        enc = tok([s.tokens for s in batch], is_split_into_words=True, truncation=True,
                  max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        with torch.no_grad():
            hidden = model(**enc, output_hidden_states=True).hidden_states[-1].numpy()
        for i, s in enumerate(batch):
            first = {}
            for t, w in enumerate(enc.word_ids(i)):
                if w is not None and w not in first:
                    first[w] = t
            for sp in spans_from_bio(s.tags):
                pos = [first[w] for w in range(sp.start, sp.end) if w in first]
                if pos:
                    vecs.append(hidden[i, pos].mean(0))
                    labels.append(sp.type)
    return np.array(vecs), labels


def plot_umap(X: np.ndarray, labels: list[str], path, seed: int = 42) -> None:
    """2-D UMAP of the vectors, coloured by label."""
    import umap

    Y = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed, compatibility_layout=True).fit_transform(X)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for lab, color in (("SKILL", "#1f77b4"), ("KNOW", "#ff7f0e")):
        m = np.array([l == lab for l in labels])
        if m.any():
            ax.scatter(Y[m, 0], Y[m, 1], s=6, alpha=0.6, color=color, label=f"{lab} ({m.sum()})")
    ax.set(xticks=[], yticks=[], title="UMAP of JobBERT span vectors (test gold spans)")
    ax.legend(frameon=False, markerscale=3)
    _save(fig, path)


def _save(fig, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
