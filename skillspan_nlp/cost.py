"""Speed and cost: sentences per second, and what 1,000 job ads would cost on a rented GPU."""

from __future__ import annotations

import time
from typing import Callable

from .data import Sentence

Predict = Callable[[list[Sentence]], list[list[str]]]


def time_throughput(predict_fn: Predict, sents: list[Sentence], warmup: int = 20) -> dict:
    """Run predict_fn once on the first `warmup` sentences (not timed: lazy set-up, CUDA kernels),
    then once on all sentences, timed. Model loading must happen before this call."""
    if warmup:
        predict_fn(sents[:warmup])
    t0 = time.perf_counter()
    preds = predict_fn(sents)
    seconds = time.perf_counter() - t0
    if len(preds) != len(sents):
        raise ValueError(f"{len(preds)} predictions for {len(sents)} sentences")
    return {"sent_per_s": len(sents) / seconds, "seconds": seconds, "n": len(sents)}


def sents_per_ad(sents: list[Sentence]) -> float:
    """Mean number of sentences per job ad. Doc ids are only unique within a source."""
    return len(sents) / len({(s.source, s.doc_id) for s in sents})


def cost_per_1k_ads(sent_per_s: float, sents_per_ad: float, units_per_hour: float,
                    price_per_unit: float) -> float:
    """Price of labelling 1,000 ads: hours of GPU time x compute units per hour x price per unit."""
    if sent_per_s <= 0:
        raise ValueError("sent_per_s must be positive")
    hours = 1000 * sents_per_ad / sent_per_s / 3600
    return hours * units_per_hour * price_per_unit
