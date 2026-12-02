"""Zero-shot extraction with GLiNER2.5 (no training: entity types are given as names/descriptions).

The sentence tokens are joined with single spaces, so the character offsets GLiNER returns
map back to whole words exactly. Overlapping predictions keep the more confident one.
"""

from __future__ import annotations

from .data import Sentence, Span, bio_from_spans

DEFAULT_MODEL = "fastino/gliner2.5-base-v1"


def char_span_to_words(tokens: list[str], start: int, end: int) -> tuple[int, int]:
    """Word range [a, b) covering the characters [start, end) of ' '.join(tokens)."""
    a = b = None
    pos = 0
    for i, t in enumerate(tokens):
        t_end = pos + len(t)
        if a is None and start < t_end:
            a = i
        if pos < end:
            b = i + 1
        pos = t_end + 1
    return a, b


class GlinerTagger:
    def __init__(self, labels: dict[str, str], threshold: float, model_name: str = DEFAULT_MODEL,
                 descriptions: dict[str, str] | None = None, batch_size: int = 16, model=None):
        """labels: our type ("SKILL"/"KNOW") -> GLiNER label name; descriptions: optional
        one-line definitions per type, passed to GLiNER with the names."""
        self.labels, self.threshold, self.batch_size = labels, threshold, batch_size
        self.descriptions = descriptions
        if model is None:
            from gliner2 import AutoExtractor

            model = AutoExtractor.from_pretrained(model_name)
        self.model = model

    def _entity_types(self):
        if self.descriptions:
            return {self.labels[t]: self.descriptions[t] for t in self.labels}
        return list(self.labels.values())

    def candidates(self, sents: list[Sentence]) -> list[list[tuple[float, Span]]]:
        """All predicted (confidence, word span) pairs at or above the threshold."""
        name_to_type = {v: k for k, v in self.labels.items()}
        results = self.model.batch_extract_entities(
            [" ".join(s.tokens) for s in sents], self._entity_types(), batch_size=self.batch_size,
            threshold=self.threshold, include_spans=True, include_confidence=True,
        )
        out = []
        for s, res in zip(sents, results):
            cands = []
            for name, ents in res.get("entities", {}).items():
                for e in ents:
                    a, b = char_span_to_words(s.tokens, e["start"], e["end"])
                    if a is not None and b is not None and b > a:
                        cands.append((float(e["confidence"]), Span(a, b, name_to_type[name])))
            out.append(cands)
        return out

    @staticmethod
    def select(cands: list[tuple[float, Span]], n: int, threshold: float) -> list[str]:
        """BIO tags from candidates: drop those below threshold, resolve overlaps by confidence."""
        taken = [False] * n
        kept = []
        for conf, sp in sorted(cands, key=lambda c: -c[0]):
            if conf >= threshold and not any(taken[sp.start:sp.end]):
                kept.append(sp)
                for i in range(sp.start, sp.end):
                    taken[i] = True
        return bio_from_spans(kept, n)

    def predict(self, sents: list[Sentence]) -> list[list[str]]:
        return [self.select(c, len(s.tokens), self.threshold)
                for s, c in zip(sents, self.candidates(sents))]
