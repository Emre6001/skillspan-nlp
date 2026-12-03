"""Fine-tuning BERT-style encoders for token classification (BIO tagging).

Each word gets the label of its *first* sub-token; the other sub-tokens and the special
tokens ([CLS], [SEP], padding) get -100, which the loss ignores. Words cut off by the
128-sub-token limit are predicted as "O".
"""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from .data import Sentence
from .evaluate import score

LABELS = ["O", "B-SKILL", "I-SKILL", "B-KNOW", "I-KNOW"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
MAX_LENGTH = 128


def _has_cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def align_labels(word_ids: list[int | None], word_tags: list[str]) -> list[int]:
    """Sub-token label ids: first sub-token of each word gets its tag, the rest -100."""
    out, prev = [], None
    for w in word_ids:
        if w is None or w == prev:
            out.append(-100)
        else:
            out.append(LABEL2ID[word_tags[w]])
        prev = w
    return out


def lengthened_steps(n_train: int, batch_size: int, epochs: int, min_steps: int) -> int | None:
    """min_steps if `epochs` epochs would give fewer training steps than that, else None."""
    return min_steps if math.ceil(n_train / batch_size) * epochs < min_steps else None


def _encode(tokenizer, sents: list[Sentence]):
    from datasets import Dataset

    enc = tokenizer([s.tokens for s in sents], is_split_into_words=True,
                    truncation=True, max_length=MAX_LENGTH)
    enc["labels"] = [align_labels(enc.word_ids(i), s.tags) for i, s in enumerate(sents)]
    return Dataset.from_dict(dict(enc))


def _metrics(eval_pred) -> dict:
    """Strict span F1 on the first-sub-token positions (the words BERT saw)."""
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    gold_tags, pred_tags = [], []
    for p_row, l_row in zip(preds, labels):
        keep = l_row != -100
        gold_tags.append([LABELS[i] for i in l_row[keep]])
        pred_tags.append([LABELS[i] for i in p_row[keep]])
    return {"f1": score(gold_tags, pred_tags)["micro"]["f1"]}


def train_tagger(model_name: str, train: list[Sentence], val: list[Sentence], lr: float,
                 epochs: int, seed: int, out_dir: str, batch_size: int = 16, min_steps: int = 0) -> dict:
    """Fine-tune with early stopping on validation strict F1; saves the best model to out_dir.

    Small training sets give very few steps in `epochs` epochs (100 sentences: 35). If that is
    below min_steps, train for min_steps instead, with `epochs` evenly spaced validation checks
    and no early stopping. The best check is still the model that is kept."""
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, EarlyStoppingCallback,
                              Trainer, TrainingArguments, set_seed)

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(LABELS), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(LABELS)), label2id=LABEL2ID,
    )
    # local disk, not out_dir: on Google Drive, deleted checkpoints (~1.3 GB each) pile up in the trash
    ckpt_dir = Path(tempfile.mkdtemp(prefix="skillspan_ckpt_"))
    long_steps = lengthened_steps(len(train), batch_size, epochs, min_steps)
    total_steps = long_steps or math.ceil(len(train) / batch_size) * epochs
    if long_steps:
        every = max(1, long_steps // epochs)
        schedule = dict(max_steps=long_steps, eval_strategy="steps", eval_steps=every,
                        save_strategy="steps", save_steps=every)
    else:
        schedule = dict(num_train_epochs=epochs, eval_strategy="epoch", save_strategy="epoch")
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        # 10% warmup, as an integer step count (works on transformers 4.x and 5.x)
        warmup_steps=int(0.1 * total_steps),
        **schedule,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=seed,
        report_to="none",
        fp16=_has_cuda(),  # mixed precision on GPU: ~2x faster on a T4
        logging_strategy="epoch",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=_encode(tok, train),
        eval_dataset=_encode(tok, val),
        data_collator=DataCollatorForTokenClassification(tok),
        compute_metrics=_metrics,
        callbacks=[] if long_steps else [EarlyStoppingCallback(early_stopping_patience=2)],
    )
    t0 = time.time()
    trainer.train()
    seconds = time.time() - t0

    evals = [h for h in trainer.state.log_history if "eval_f1" in h]
    best = max(evals, key=lambda h: h["eval_f1"])
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    return {"best_val_f1": best["eval_f1"], "best_epoch": int(round(best["epoch"])),
            "train_seconds": seconds, "out_dir": str(out_dir)}


def predict_tagger(model_dir: str, sents: list[Sentence], batch_size: int = 32) -> list[list[str]]:
    """Word-level tags for each sentence; words beyond the sub-token limit get "O"."""
    return load_tagger(model_dir, batch_size)(sents)


def load_tagger(model_dir: str, batch_size: int = 32):
    """Load a fine-tuned tagger once; returns predict(sents) -> word-level tags."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device).eval()
    return lambda sents: _predict(tok, model, device, sents, batch_size)


def _predict(tok, model, device, sents: list[Sentence], batch_size: int) -> list[list[str]]:
    import torch

    id2label = model.config.id2label
    out: list[list[str]] = []
    for b in range(0, len(sents), batch_size):
        batch = sents[b : b + batch_size]
        enc = tok([s.tokens for s in batch], is_split_into_words=True, truncation=True,
                  max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        pred_ids = logits.argmax(-1).cpu().numpy()
        for i, s in enumerate(batch):
            tags = ["O"] * len(s.tokens)
            prev = None
            for pos, w in enumerate(enc.word_ids(i)):
                if w is not None and w != prev:
                    tags[w] = id2label[int(pred_ids[i, pos])]
                prev = w
            out.append(tags)
    return out
