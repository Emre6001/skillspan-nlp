from skillspan_nlp.data import Sentence
from skillspan_nlp.gliner_tagger import GlinerTagger, char_span_to_words


def S(tokens):
    return Sentence(0, 0, tokens, ["O"] * len(tokens), "tech")


class FakeGliner:
    """Returns canned results in GLiNER2's batch_extract_entities format."""

    def __init__(self, results):
        self.results, self.calls = results, []

    def batch_extract_entities(self, texts, entity_types, **kw):
        self.calls.append((texts, entity_types, kw))
        return self.results


def ent(text, start, end, conf):
    return {"text": text, "start": start, "end": end, "confidence": conf}


def test_char_span_to_words():
    toks = ["Experience", "with", "node.js", "."]  # "Experience with node.js ."
    assert char_span_to_words(toks, 16, 23) == (2, 3)
    assert char_span_to_words(toks, 0, 15) == (0, 2)
    assert char_span_to_words(toks, 18, 23) == (2, 3)  # partial token expands to whole word


def test_predict_maps_offsets_to_tags():
    toks = ["Experience", "with", "node.js", "and", "communicate", "efficiently", "."]
    fake = FakeGliner([{"entities": {
        "knowledge": [ent("node.js", 16, 23, 0.99)],
        "skill": [ent("communicate efficiently", 28, 51, 0.87)],
    }}])
    tagger = GlinerTagger(labels={"SKILL": "skill", "KNOW": "knowledge"}, threshold=0.5, model=fake)
    assert tagger.predict([S(toks)]) == [["O", "O", "B-KNOW", "O", "B-SKILL", "I-SKILL", "O"]]


def test_predict_drops_below_threshold():
    fake = FakeGliner([{"entities": {"knowledge": [ent("Python", 0, 6, 0.4)], "skill": []}}])
    tagger = GlinerTagger(labels={"SKILL": "skill", "KNOW": "knowledge"}, threshold=0.5, model=fake)
    assert tagger.predict([S(["Python", "rocks"])]) == [["O", "O"]]


def test_predict_overlap_keeps_more_confident():
    fake = FakeGliner([{"entities": {
        "knowledge": [ent("machine learning", 0, 16, 0.6)],
        "skill": [ent("machine learning models", 0, 23, 0.9)],
    }}])
    tagger = GlinerTagger(labels={"SKILL": "skill", "KNOW": "knowledge"}, threshold=0.5, model=fake)
    assert tagger.predict([S(["machine", "learning", "models"])]) == [["B-SKILL", "I-SKILL", "I-SKILL"]]


def test_predict_passes_descriptions_and_lengths_match():
    fake = FakeGliner([{"entities": {"skill": [], "knowledge": []}}] * 2)
    tagger = GlinerTagger(labels={"SKILL": "skill", "KNOW": "knowledge"}, threshold=0.3, model=fake,
                          descriptions={"SKILL": "an ability", "KNOW": "a tool"})
    out = tagger.predict([S(["a", "b"]), S(["c"])])
    assert [len(o) for o in out] == [2, 1]
    texts, types, kw = fake.calls[0]
    assert texts == ["a b", "c"] and types == {"skill": "an ability", "knowledge": "a tool"}
    assert kw["include_spans"] and kw["include_confidence"]
