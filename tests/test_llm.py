import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from skillspan_nlp import io
from skillspan_nlp.data import Sentence, load_split
from skillspan_nlp.llm import (
    SimIndex,
    build_messages,
    build_similarity_index,
    parse_output,
    run_llm,
    select_examples,
    spans_to_bio,
)

FIXTURE = str(Path(__file__).parent / "fixtures" / "mini_skillspan.jsonl")


# --- span text -> BIO (Review Focus 1) ---

def test_map_case_insensitive_and_every_occurrence():
    toks = ["Experience", "with", "Node.js", "and", "node.js"]
    tags, h = spans_to_bio(toks, [{"text": "node.js", "type": "KNOWLEDGE"}])
    assert tags == ["O", "O", "B-KNOW", "O", "B-KNOW"] and h == 0


def test_map_punctuation_split_tokens():
    toks = ["JavaScript", "/", "Typescript"]
    tags, _ = spans_to_bio(toks, [{"text": "JavaScript/Typescript", "type": "KNOWLEDGE"}])
    assert tags == ["B-KNOW", "I-KNOW", "I-KNOW"]
    tags, _ = spans_to_bio(toks, [{"text": "JavaScript / Typescript", "type": "KNOWLEDGE"}])
    assert tags == ["B-KNOW", "I-KNOW", "I-KNOW"]


def test_map_multi_token_skill():
    toks = ["You", "communicate", "efficiently", "with", "people", "."]
    tags, h = spans_to_bio(toks, [{"text": "communicate efficiently  with people", "type": "SKILL"}])
    assert tags == ["O", "B-SKILL", "I-SKILL", "I-SKILL", "I-SKILL", "O"] and h == 0


def test_map_only_whole_tokens():
    # "Java" must not match inside the token "JavaScript"
    tags, h = spans_to_bio(["JavaScript", "skills"], [{"text": "Java", "type": "KNOWLEDGE"}])
    assert tags == ["O", "O"] and h == 1


def test_map_hallucinated_counted():
    tags, h = spans_to_bio(["Python", "skills"], [{"text": "Java", "type": "KNOWLEDGE"}])
    assert tags == ["O", "O"] and h == 1


def test_map_overlapping_items_keep_longer():
    toks = ["machine", "learning", "models"]
    items = [{"text": "learning", "type": "KNOWLEDGE"}, {"text": "machine learning models", "type": "SKILL"}]
    tags, h = spans_to_bio(toks, items)
    assert tags == ["B-SKILL", "I-SKILL", "I-SKILL"] and h == 0


def test_map_empty_items():
    assert spans_to_bio(["a", "b"], []) == (["O", "O"], 0)


# --- parsing model output ---

def test_parse_output_handles_prose_and_bad_json():
    assert parse_output('Sure! [{"text":"SQL","type":"KNOWLEDGE"}]') == [{"text": "SQL", "type": "KNOWLEDGE"}]
    assert parse_output("no json here") is None
    assert parse_output('[{"text": "SQL", "type": ') is None


def test_parse_code_fence():
    assert parse_output('```json\n[{"text": "teamwork", "type": "SKILL"}]\n```') == [
        {"text": "teamwork", "type": "SKILL"}]


def test_parse_drops_malformed_items():
    out = parse_output('[{"text": "SQL", "type": "KNOWLEDGE"}, {"text": "x", "type": "OTHER"}, {"foo": 1}]')
    assert out == [{"text": "SQL", "type": "KNOWLEDGE"}]


def test_parse_empty_list_is_valid():
    assert parse_output("[]") == []


# --- prompts and example selection ---

def test_build_messages_shows_examples_as_json():
    tr = load_split("train", path=FIXTURE)
    msgs = build_messages(["We", "need", "Python"], [tr[0]])
    assert msgs[0]["role"] == "system"
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant", "user"]
    assert json.loads(msgs[2]["content"]) == [
        {"text": "machine learning", "type": "KNOWLEDGE"}, {"text": "Python", "type": "KNOWLEDGE"}]
    assert "We need Python" in msgs[-1]["content"]


def test_select_examples_train_only_and_k():
    tr = load_split("train", path=FIXTURE)
    q = tr[0]
    ex = select_examples(q, tr, k=2, strategy="random", seed=42)
    assert len(ex) == 2 and q.sent_id not in [e.sent_id for e in ex]
    assert all(any(t != "O" for t in e.tags) for e in ex)  # only sentences with spans
    assert ex == select_examples(q, tr, k=2, strategy="random", seed=42)


def test_select_examples_k0():
    tr = load_split("train", path=FIXTURE)
    assert select_examples(tr[0], tr, k=0, strategy="random", seed=42) == []


def test_select_examples_similar_uses_index():
    tr = load_split("train", path=FIXTURE)
    pool = [s for s in tr if any(t != "O" for t in s.tags)]
    emb = np.eye(len(pool), dtype=np.float32)
    index = SimIndex(pool, emb, embed=lambda texts: np.array([[0, 0, 1, 0]], dtype=np.float32))
    query = Sentence(5, 99, ["anything"], ["O"], "tech")
    assert select_examples(query, tr, k=1, strategy="similar", seed=42, index=index) == [pool[2]]


def test_select_examples_keeps_train_sentence_with_same_id_as_test_query():
    # sent_id restarts at 0 in every split: an equal id does not mean the same sentence
    tr = load_split("train", path=FIXTURE)
    pool = [s for s in tr if any(t != "O" for t in s.tags)]
    query = Sentence(5, pool[2].sent_id, ["anything"], ["O"], "tech")
    assert pool[2] in select_examples(query, tr, k=len(pool), strategy="random", seed=42)
    index = SimIndex(pool, np.eye(len(pool), dtype=np.float32),
                     embed=lambda texts: np.array([[0, 0, 1, 0]], dtype=np.float32))
    assert select_examples(query, tr, k=1, strategy="similar", seed=42, index=index) == [pool[2]]
    # a query from train itself is still never its own example
    assert pool[2] not in select_examples(pool[2], tr, k=len(pool), strategy="similar", seed=42, index=index)


def _has_span(s):
    return any(t != "O" for t in s.tags)


def test_select_examples_random_one_in_five_has_no_spans():
    tr = load_split("train", path=FIXTURE)  # sentences 2 and 5 have no spans
    query = Sentence(5, 99, ["anything"], ["O"], "tech")
    orders = set()
    for seed in range(20):
        ex = select_examples(query, tr, k=5, strategy="random", seed=seed)
        assert [_has_span(e) for e in ex].count(False) == 1 and len(ex) == 5
        orders.add([_has_span(e) for e in ex].index(False))
    assert len(orders) > 1  # the "[]" example is not always in the same place


def test_select_examples_similar_one_in_five_has_no_spans():
    tr = load_split("train", path=FIXTURE)
    sims = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], dtype=np.float32)  # sentence 5 is the most similar
    index = SimIndex(tr, np.eye(6, dtype=np.float32), embed=lambda texts: sims)
    query = Sentence(5, 99, ["anything"], ["O"], "tech")
    ids = lambda k: [e.sent_id for e in select_examples(query, tr, k, "similar", 42, index)]  # noqa: E731
    assert ids(5) == [5, 4, 3, 1, 0]  # best 4 with spans + best 1 without, most similar first
    assert ids(2) == [4, 3]


def test_select_examples_nearest_has_no_fixed_mix():
    tr = load_split("train", path=FIXTURE)  # sentences 2 and 5 have no spans
    sims = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], dtype=np.float32)
    index = SimIndex(tr, np.eye(6, dtype=np.float32), embed=lambda texts: sims)
    query = Sentence(5, 99, ["anything"], ["O"], "tech")
    ids = lambda q, k: [e.sent_id for e in select_examples(q, tr, k, "nearest", 42, index)]  # noqa: E731
    assert ids(query, 5) == [5, 4, 3, 2, 1]
    assert ids(tr[5], 2) == [4, 3]  # never the query itself


def test_similarity_index_keeps_sentences_without_spans(monkeypatch):
    class FakeST:  # avoids downloading the embedding model
        def __init__(self, name):
            pass

        def encode(self, texts, **kw):
            return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    index = build_similarity_index(load_split("train", path=FIXTURE))
    assert [s.sent_id for s in index.sents] == [0, 1, 2, 3, 4, 5] and len(index.emb) == 6


# --- running with a fake engine (Review Focus 5) ---

class FakeEngine:
    def __init__(self, replies):
        self.replies, self.seen = replies, []

    def __call__(self, batch):
        self.seen.extend(m[-1]["content"] for m in batch)
        return [self.replies.pop(0) for _ in batch]


def test_run_llm_resumes(tmp_path):
    sents = load_split("train", path=FIXTURE)[:4]
    out = tmp_path / "p.jsonl"
    io.write_jsonl(out, [{"sent_id": 0, "tags": ["O"] * 7}, {"sent_id": 1, "tags": ["O"] * 6}])
    eng = FakeEngine(["[]", '[{"text":"SQL","type":"KNOWLEDGE"}]'])  # sentence 2, then 3
    run_llm(sents, lambda s: [], out, engine=eng)
    rows = io.read_jsonl(out)
    assert [r["sent_id"] for r in rows] == [0, 1, 2, 3] and len(eng.seen) == 2
    assert rows[3]["tags"] == ["O", "B-KNOW", "O", "O", "O"] and rows[3]["parse_ok"]


def test_run_llm_retries_once_then_empty(tmp_path):
    sents = load_split("train", path=FIXTURE)[:1]
    eng = FakeEngine(["garbage", "still garbage"])
    run_llm(sents, lambda s: [], tmp_path / "p.jsonl", engine=eng)
    row = io.read_jsonl(tmp_path / "p.jsonl")[0]
    assert row["parse_ok"] is False and row["tags"] == ["O"] * 7 and len(eng.seen) == 2


# --- NuExtract3 (extraction specialist) ---

from skillspan_nlp.llm import NUEXTRACT_TEMPLATE, build_nuextract_messages, parse_nuextract


def test_nuextract_template_shape():
    assert json.loads(NUEXTRACT_TEMPLATE) == {"skills": ["verbatim-string"], "knowledge": ["verbatim-string"]}


def test_build_nuextract_messages_examples_as_developer():
    tr = load_split("train", path=FIXTURE)
    msgs = build_nuextract_messages(["We", "need", "Python"], [tr[0]])
    assert [m["role"] for m in msgs] == ["developer", "user"]
    ex_in, ex_out = msgs[0]["content"]
    assert ex_in["text"] == " ".join(tr[0].tokens)
    assert json.loads(ex_out["text"]) == {"skills": [], "knowledge": ["machine learning", "Python"]}
    assert msgs[1]["content"] == [{"type": "text", "text": "We need Python"}]


def test_parse_nuextract():
    out = parse_nuextract('{"skills": ["communicate efficiently"], "knowledge": ["SQL", null]}')
    assert out == [{"text": "communicate efficiently", "type": "SKILL"}, {"text": "SQL", "type": "KNOWLEDGE"}]
    assert parse_nuextract('{"skills": null, "knowledge": []}') == []
    assert parse_nuextract("nope") is None


def test_run_llm_custom_build_and_parse(tmp_path):
    sents = load_split("train", path=FIXTURE)[:1]
    eng = FakeEngine(['{"skills": [], "knowledge": ["Python"]}'])
    run_llm(sents, lambda s: [], tmp_path / "p.jsonl", engine=eng,
            build_fn=build_nuextract_messages, parse_fn=parse_nuextract)
    row = io.read_jsonl(tmp_path / "p.jsonl")[0]
    assert row["tags"] == ["O", "O", "O", "O", "O", "B-KNOW", "O"] and row["parse_ok"]


def test_vllm_dtype_by_compute_capability():
    from skillspan_nlp.llm import vllm_dtype

    assert vllm_dtype((7, 5)) == "half"  # T4: no bfloat16
    assert vllm_dtype((8, 9)) == "auto"  # L4
    assert vllm_dtype((8, 0)) == "auto"  # A100


def test_context_fits_longest_prompt_plus_answer():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_llm import MODELS

    longest = {"qwen": 7377, "nuextract": 4864}  # measured: test set, 10 nearest examples
    for name, prompt_tokens in longest.items():
        eng = MODELS[name]["engine"]
        assert eng["max_model_len"] >= prompt_tokens + eng["max_tokens"], name
