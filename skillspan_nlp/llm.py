"""Prompting LLMs for skill/knowledge extraction.

The model gets a sentence and returns a JSON list of {"text": ..., "type": "SKILL"|"KNOWLEDGE"}.
We map each returned text back onto the sentence's tokens to get BIO tags. Texts that do
not occur in the sentence are counted as hallucinated spans.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import io
from .data import Sentence, Span, bio_from_spans, spans_from_bio

TYPE_TO_JSON = {"SKILL": "SKILL", "KNOW": "KNOWLEDGE"}
JSON_TO_TYPE = {v: k for k, v in TYPE_TO_JSON.items()}

SYSTEM_PROMPT = """You extract skills and knowledge from sentences of English job ads.

SKILL: something a person is able to do - an ability, competence or task, usually a verb \
phrase or soft skill. Examples: "communicate efficiently with people", "work independently", \
"design scalable APIs", "leadership".
KNOWLEDGE: something a person knows about - a tool, technology, programming language, \
framework, field, domain or certification, usually a noun phrase. Examples: "Python", \
"node.js", "machine learning", "AWS", "accounting".

Rules:
- Copy each span exactly as it appears in the sentence (same words, same order).
- Do not paraphrase, merge or invent spans. Spans must not overlap.
- Most sentences contain no skills or knowledge: then answer [].
- Answer with a JSON list only, e.g. [{"text": "Python", "type": "KNOWLEDGE"}]."""

JSON_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"text": {"type": "string"}, "type": {"enum": ["SKILL", "KNOWLEDGE"]}},
        "required": ["text", "type"],
    },
}


def gold_items(s: Sentence) -> list[dict]:
    """A sentence's gold spans in the model's JSON answer format."""
    return [{"text": " ".join(s.tokens[sp.start:sp.end]), "type": TYPE_TO_JSON[sp.type]}
            for sp in spans_from_bio(s.tags)]


def _user(tokens: list[str]) -> str:
    return f"Sentence: {' '.join(tokens)}"


def build_messages(tokens: list[str], examples: list[Sentence]) -> list[dict]:
    """Chat messages: system prompt, k worked examples (user/assistant pairs), the query."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        msgs.append({"role": "user", "content": _user(ex.tokens)})
        msgs.append({"role": "assistant", "content": json.dumps(gold_items(ex), ensure_ascii=False)})
    msgs.append({"role": "user", "content": _user(tokens)})
    return msgs


def parse_output(text: str) -> list[dict] | None:
    """First JSON list in the text; malformed items are dropped. None if no valid list."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\[", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list):
            return [it for it in obj if isinstance(it, dict) and isinstance(it.get("text"), str)
                    and it.get("type") in JSON_TO_TYPE and it["text"].strip()]
    return None


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def _occurrences(tokens: list[str], text: str) -> list[tuple[int, int]]:
    """(start, end) token ranges whose concatenation equals text (case/space-insensitive)."""
    target, low = _norm(text), [_norm(t) for t in tokens]
    hits = []
    for i in range(len(low)):
        acc = ""
        for j in range(i, len(low)):
            acc += low[j]
            if len(acc) >= len(target):
                if acc == target:
                    hits.append((i, j + 1))
                break
    return hits


def spans_to_bio(tokens: list[str], items: list[dict]) -> tuple[list[str], int]:
    """Tag every non-overlapping occurrence of each item (longer items first).
    Returns (tags, number of items that occur nowhere in the sentence)."""
    taken = [False] * len(tokens)
    spans, halluc = [], 0
    for it in sorted(items, key=lambda x: -len(_norm(x["text"]))):
        occ = _occurrences(tokens, it["text"])
        if not occ:
            halluc += 1
            continue
        for a, b in occ:
            if not any(taken[a:b]):
                spans.append(Span(a, b, JSON_TO_TYPE[it["type"]]))
                for i in range(a, b):
                    taken[i] = True
    return bio_from_spans(spans, len(tokens)), halluc


@dataclass
class SimIndex:
    sents: list[Sentence]
    emb: np.ndarray  # (n, d), L2-normalised
    embed: Callable[[list[str]], np.ndarray]  # texts -> normalised vectors


def build_similarity_index(pool: list[Sentence],
                           model: str = "sentence-transformers/all-MiniLM-L6-v2") -> SimIndex:
    """MiniLM embeddings of the pool sentences (with and without spans)."""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model)
    embed = lambda texts: st.encode(texts, normalize_embeddings=True, convert_to_numpy=True)  # noqa: E731
    return SimIndex(pool, embed([" ".join(s.tokens) for s in pool]), embed)


def _has_span(s: Sentence) -> bool:
    return any(t != "O" for t in s.tags)


def select_examples(query: Sentence, pool: list[Sentence], k: int, strategy: str, seed: int,
                    index: SimIndex | None = None) -> list[Sentence]:
    """k few-shot examples from the training pool, never the query itself.

    One in five has no spans, so the model also sees the answer "no skills here" (67% of the
    training sentences have none); the others have at least one span. "nearest" has no such rule:
    it takes the k most similar sentences, so the mix follows the data."""
    if k == 0:
        return []
    n_empty = k // 5
    if strategy == "random":
        cands = [s for s in pool if _has_span(s) and s != query]
        empty = [s for s in pool if not _has_span(s) and s != query]
        rng = random.Random(f"{seed}-{query.sent_id}")
        chosen = (rng.sample(cands, min(k - n_empty, len(cands)))
                  + rng.sample(empty, min(n_empty, len(empty))))
        rng.shuffle(chosen)
        return chosen
    if strategy in ("similar", "nearest"):
        if index is None:
            raise ValueError(f"strategy={strategy!r} needs an index")
        sims = index.emb @ index.embed([" ".join(query.tokens)])[0]
        order = [i for i in np.argsort(-sims) if index.sents[i] != query]
        if strategy == "nearest":
            return [index.sents[i] for i in order[:k]]
        with_spans = [i for i in order if _has_span(index.sents[i])][:k - n_empty]
        empty = [i for i in order if not _has_span(index.sents[i])][:n_empty]
        keep = {*with_spans, *empty}
        return [index.sents[i] for i in order if i in keep]  # most similar first
    raise ValueError(f"unknown strategy {strategy!r}")


# --- NuExtract3: an LLM fine-tuned for template-based extraction -------------------------

NUEXTRACT_TEMPLATE = json.dumps({"skills": ["verbatim-string"], "knowledge": ["verbatim-string"]})
NUEXTRACT_INSTRUCTIONS = (
    "skills: abilities, competences or tasks a person can perform (often verb phrases or soft "
    "skills), copied exactly from the sentence. knowledge: tools, technologies, programming "
    "languages, frameworks, fields, domains or certifications, copied exactly. Spans must not "
    "overlap. Most job-ad sentences contain neither: then return empty lists."
)


def _nuextract_answer(s: Sentence) -> str:
    items = gold_items(s)
    return json.dumps({"skills": [i["text"] for i in items if i["type"] == "SKILL"],
                       "knowledge": [i["text"] for i in items if i["type"] == "KNOWLEDGE"]},
                      ensure_ascii=False)


def build_nuextract_messages(tokens: list[str], examples: list[Sentence]) -> list[dict]:
    """NuExtract3 format: each example is a developer message [input, expected output];
    the template and instructions go in chat_template_kwargs (see make_vllm_engine)."""
    msgs = [{"role": "developer", "content": [
        {"type": "text", "text": " ".join(ex.tokens)},
        {"type": "text", "text": _nuextract_answer(ex)},
    ]} for ex in examples]
    msgs.append({"role": "user", "content": [{"type": "text", "text": " ".join(tokens)}]})
    return msgs


def parse_nuextract(text: str) -> list[dict] | None:
    """{"skills": [...], "knowledge": [...]} -> our item list. None if no JSON object."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out = []
            for key, typ in (("skills", "SKILL"), ("knowledge", "KNOWLEDGE")):
                for t in obj.get(key) or []:
                    if isinstance(t, str) and t.strip():
                        out.append({"text": t, "type": typ})
            return out
    return None


NUEXTRACT_CHAT_KWARGS = {"template": NUEXTRACT_TEMPLATE, "instructions": NUEXTRACT_INSTRUCTIONS,
                         "enable_thinking": False}

Engine = Callable[[list[list[dict]]], list[str]]


def run_llm(sents: list[Sentence], examples_fn: Callable[[Sentence], list[Sentence]], out_path,
            engine: Engine, batch_size: int = 256, build_fn=build_messages, parse_fn=parse_output) -> None:
    """Prompt the engine for each sentence not yet in out_path; append one row per sentence.
    Unparseable answers are retried once, then counted as empty (all "O")."""
    done = io.done_ids(out_path)
    todo = [s for s in sents if s.sent_id not in done]
    for b in range(0, len(todo), batch_size):
        batch = todo[b:b + batch_size]
        msgs = [build_fn(s.tokens, examples_fn(s)) for s in batch]
        raw = engine(msgs)
        parsed = [parse_fn(r) for r in raw]
        retry = [i for i, p in enumerate(parsed) if p is None]
        if retry:
            again = engine([msgs[i] for i in retry])
            for i, r in zip(retry, again):
                raw[i], parsed[i] = r, parse_fn(r)
        for s, r, p in zip(batch, raw, parsed):
            tags, halluc = spans_to_bio(s.tokens, p) if p is not None else (["O"] * len(s.tokens), 0)
            io.append_jsonl(out_path, {"sent_id": s.sent_id, "raw": r, "items": p or [], "tags": tags,
                                       "n_halluc": halluc, "parse_ok": p is not None})


def vllm_dtype(capability: tuple[int, int]) -> str:
    """GPUs before compute capability 8.0 (e.g. T4) have no bfloat16: use float16 there."""
    return "half" if capability < (8, 0) else "auto"


def make_vllm_engine(model: str, temperature: float = 0.0, max_tokens: int = 256,
                     guided_json: bool = True, chat_template_kwargs: dict | None = None,
                     **llm_kwargs) -> Engine:
    """vLLM chat engine (GPU only). JSON-constrained decoding when guided_json is True
    (our list schema; turn it off for NuExtract, which has its own output format)."""
    import torch
    from vllm import LLM, SamplingParams

    llm_kwargs.setdefault("dtype", vllm_dtype(torch.cuda.get_device_capability()))
    llm = LLM(model=model, **llm_kwargs)
    kw = {}
    if guided_json:
        try:  # vLLM >= 0.10
            from vllm.sampling_params import StructuredOutputsParams
            kw["structured_outputs"] = StructuredOutputsParams(json=JSON_SCHEMA)
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            kw["guided_decoding"] = GuidedDecodingParams(json=JSON_SCHEMA)
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, **kw)

    def engine(batch: list[list[dict]]) -> list[str]:
        outs = llm.chat(batch, params, use_tqdm=False, chat_template_kwargs=chat_template_kwargs)
        return [o.outputs[0].text for o in outs]

    return engine
