"""Non-neural baselines: a dictionary (gazetteer) lookup and a CRF with hand-made features."""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict
from functools import lru_cache

import sklearn_crfsuite

from .data import TYPES, Sentence, Span, bio_from_spans, spans_from_bio
from .evaluate import score


class DictionaryTagger:
    """Tags every phrase seen as a span in training (lowercased, longest match first).

    Shows how much of the task is memorisation of known skill/knowledge phrases.
    """

    def fit(self, train: list[Sentence]) -> "DictionaryTagger":
        counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for s in train:
            for sp in spans_from_bio(s.tags):
                counts[tuple(t.lower() for t in s.tokens[sp.start : sp.end])][sp.type] += 1
        # most frequent type; ties -> SKILL (same priority as the tag merge)
        self.lexicon = {
            k: sorted(c.items(), key=lambda x: (-x[1], TYPES.index(x[0])))[0][0]
            for k, c in counts.items()
        }
        self.max_len = max((len(k) for k in self.lexicon), default=0)
        return self

    def predict(self, sents: list[Sentence]) -> list[list[str]]:
        out = []
        for s in sents:
            low = [t.lower() for t in s.tokens]
            spans, i = [], 0
            while i < len(low):
                for n in range(min(self.max_len, len(low) - i), 0, -1):
                    typ = self.lexicon.get(tuple(low[i : i + n]))
                    if typ:
                        spans.append(Span(i, i + n, typ))
                        i += n
                        break
                else:
                    i += 1
            out.append(bio_from_spans(spans, len(low)))
        return out


def _shape(word: str) -> str:
    s = re.sub("[A-Z]", "X", word)
    s = re.sub("[a-z]", "x", s)
    return re.sub("[0-9]", "d", s)


def word2features(tokens: list[str], pos: list[str], i: int) -> dict:
    """Classic CRF features for token i plus its +-2 neighbours."""
    w = tokens[i]
    f = {
        "bias": 1.0,
        "lower": w.lower(),
        "suffix2": w[-2:].lower(),
        "suffix3": w[-3:].lower(),
        "shape": _shape(w),
        "is_title": w.istitle(),
        "is_upper": w.isupper(),
        "is_digit": w.isdigit(),
        "pos": pos[i],
    }
    for off in (-2, -1, 1, 2):
        j = i + off
        key = f"{off:+d}"
        if 0 <= j < len(tokens):
            f[f"{key}:lower"] = tokens[j].lower()
            f[f"{key}:pos"] = pos[j]
            f[f"{key}:is_title"] = tokens[j].istitle()
        else:
            f[f"{key}:lower"] = "BOS" if j < 0 else "EOS"
    return f


@lru_cache(maxsize=1)
def _spacy():
    import spacy

    return spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])


def spacy_pos(tokens: list[str]) -> list[str]:
    """POS tags for pre-tokenised words (no re-tokenisation)."""
    from spacy.tokens import Doc

    nlp = _spacy()
    doc = Doc(nlp.vocab, words=tokens)
    for _, proc in nlp.pipeline:
        doc = proc(doc)
    return [t.pos_ for t in doc]


class CRFTagger:
    def __init__(self, c1: float, c2: float, pos_fn=spacy_pos, max_iterations: int = 100):
        self.c1, self.c2, self.pos_fn, self.max_iterations = c1, c2, pos_fn, max_iterations
        self._pos_cache: dict[tuple[str, ...], list[str]] = {}

    def _features(self, s: Sentence) -> list[dict]:
        key = tuple(s.tokens)
        if key not in self._pos_cache:
            self._pos_cache[key] = self.pos_fn(s.tokens)
        pos = self._pos_cache[key]
        return [word2features(s.tokens, pos, i) for i in range(len(s.tokens))]

    def fit(self, train: list[Sentence]) -> "CRFTagger":
        self.model = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=self.c1, c2=self.c2,
            max_iterations=self.max_iterations, all_possible_transitions=True,
        )
        self.model.fit([self._features(s) for s in train], [s.tags for s in train])
        return self

    def predict(self, sents: list[Sentence]) -> list[list[str]]:
        return [list(p) for p in self.model.predict([self._features(s) for s in sents])]


def tune_crf(train, val, grid: dict, pos_fn=spacy_pos) -> tuple[dict, list[dict]]:
    """Grid search over c1 x c2 on validation strict micro F1."""
    rows = []
    shared = CRFTagger(0, 0, pos_fn=pos_fn)  # reuse its POS cache across configs
    for c1, c2 in itertools.product(grid["c1"], grid["c2"]):
        crf = CRFTagger(c1, c2, pos_fn=pos_fn)
        crf._pos_cache = shared._pos_cache
        crf.fit(train)
        f1 = score([s.tags for s in val], crf.predict(val))["micro"]["f1"]
        rows.append({"c1": c1, "c2": c2, "val_f1": f1})
    best = max(rows, key=lambda r: r["val_f1"])
    return dict(best), rows
