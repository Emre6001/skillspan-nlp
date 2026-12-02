"""Loading SkillSpan and converting between BIO tags and spans.

SkillSpan has two independent BIO layers per token (`tags_skill`, `tags_knowledge`)
with bare tags "B"/"I"/"O". We merge them into one tag sequence over the label set
O, B-SKILL, I-SKILL, B-KNOW, I-KNOW. Where a skill span and a knowledge span overlap,
the longer span is kept (ties go to SKILL) and the other is counted as lost.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

TYPES = ("SKILL", "KNOW")


@dataclass
class Sentence:
    doc_id: int  # job-ad id (`idx` in the dataset)
    sent_id: int  # position within the split
    tokens: list[str]
    tags: list[str]  # merged BIO tags, one per token
    source: str  # "tech" or "house"


@dataclass(frozen=True)
class Span:
    start: int
    end: int  # exclusive
    type: str  # "SKILL" or "KNOW"

    def __len__(self) -> int:
        return self.end - self.start


def spans_from_bio(tags: list[str]) -> list[Span]:
    """Extract spans from typed BIO tags.

    Lenient like seqeval: an I- tag that does not continue an open span of the same
    type starts a new span.
    """
    spans: list[Span] = []
    start, cur = None, None
    for i, tag in enumerate(tags):
        prefix, _, typ = tag.partition("-")
        continues = prefix == "I" and cur == typ
        if start is not None and not continues:
            spans.append(Span(start, i, cur))
            start, cur = None, None
        if prefix in ("B", "I") and not continues:
            start, cur = i, typ
    if start is not None:
        spans.append(Span(start, len(tags), cur))
    return spans


def bio_from_spans(spans: list[Span], n: int) -> list[str]:
    """Write spans into a BIO tag list of length n (spans must not overlap)."""
    tags = ["O"] * n
    for sp in spans:
        tags[sp.start] = f"B-{sp.type}"
        for i in range(sp.start + 1, sp.end):
            tags[i] = f"I-{sp.type}"
    return tags


def _typed(layer: list[str], typ: str) -> list[str]:
    return [t if t == "O" else f"{t}-{typ}" for t in layer]


def merge_tags(skill: list[str], know: list[str]) -> tuple[list[str], int]:
    """Merge the two SkillSpan layers; returns (merged tags, number of spans dropped)."""
    candidates = spans_from_bio(_typed(skill, "SKILL")) + spans_from_bio(_typed(know, "KNOW"))
    # longest first; on equal length SKILL before KNOW
    candidates.sort(key=lambda s: (-len(s), TYPES.index(s.type), s.start))
    taken = [False] * len(skill)
    kept: list[Span] = []
    for sp in candidates:
        if not any(taken[sp.start : sp.end]):
            kept.append(sp)
            for i in range(sp.start, sp.end):
                taken[i] = True
    return bio_from_spans(kept, len(skill)), len(candidates) - len(kept)


def _from_rows(rows) -> list[Sentence]:
    out = []
    for i, r in enumerate(rows):
        tags, _ = merge_tags(list(r["tags_skill"]), list(r["tags_knowledge"]))
        out.append(Sentence(int(r["idx"]), i, list(r["tokens"]), tags, r["source"]))
    return out


def load_raw(split: str, path: str | None = None) -> list[dict]:
    """Raw SkillSpan rows (both layers kept), from Hugging Face or a local JSONL file."""
    if path is not None:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    from datasets import load_dataset

    return list(load_dataset("jjzha/skillspan", split=split))


def load_split(split: str, path: str | None = None) -> list[Sentence]:
    """Load a split ("train", "validation", "test") as merged-tag Sentences."""
    return _from_rows(load_raw(split, path))


def subsample(sents: list[Sentence], n: int, seed: int) -> list[Sentence]:
    """Seeded random subset of n sentences, returned in original order."""
    if n >= len(sents):
        return list(sents)
    picked = random.Random(seed).sample(range(len(sents)), n)
    return [sents[i] for i in sorted(picked)]


def find_duplicates(a: list[Sentence], b: list[Sentence]) -> set[int]:
    """sent_ids in b whose lowercased token sequence also occurs in a."""
    seen = {tuple(t.lower() for t in s.tokens) for s in a}
    return {s.sent_id for s in b if tuple(t.lower() for t in s.tokens) in seen}
