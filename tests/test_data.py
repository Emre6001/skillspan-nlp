from pathlib import Path

from skillspan_nlp.data import (
    Sentence,
    Span,
    bio_from_spans,
    find_duplicates,
    load_split,
    merge_tags,
    spans_from_bio,
    subsample,
)

FIXTURE = str(Path(__file__).parent / "fixtures" / "mini_skillspan.jsonl")


def test_merge_keeps_longer_span_and_counts_loss():
    skill = ["B", "I", "I", "O"]
    know = ["O", "B", "O", "O"]
    tags, lost = merge_tags(skill, know)
    assert tags == ["B-SKILL", "I-SKILL", "I-SKILL", "O"] and lost == 1


def test_merge_longer_knowledge_wins():
    tags, lost = merge_tags(["O", "B", "O"], ["B", "I", "I"])
    assert tags == ["B-KNOW", "I-KNOW", "I-KNOW"] and lost == 1


def test_merge_equal_length_prefers_skill():
    tags, lost = merge_tags(["B", "I"], ["B", "I"])
    assert tags == ["B-SKILL", "I-SKILL"] and lost == 1


def test_merge_no_overlap():
    tags, lost = merge_tags(["B", "O", "O"], ["O", "O", "B"])
    assert tags == ["B-SKILL", "O", "B-KNOW"] and lost == 0


def test_spans_roundtrip():
    tags = ["B-SKILL", "I-SKILL", "O", "B-KNOW"]
    assert bio_from_spans(spans_from_bio(tags), 4) == tags


def test_adjacent_spans_stay_separate():
    assert spans_from_bio(["B-KNOW", "B-KNOW"]) == [Span(0, 1, "KNOW"), Span(1, 2, "KNOW")]


def test_orphan_I_starts_span():  # Review Focus 3
    assert spans_from_bio(["O", "I-KNOW", "I-KNOW"]) == [Span(1, 3, "KNOW")]
    assert spans_from_bio(["B-KNOW", "I-SKILL"]) == [Span(0, 1, "KNOW"), Span(1, 2, "SKILL")]


def test_load_split_from_fixture():
    s = load_split("train", path=FIXTURE)
    assert len(s) == 6
    assert s[0] == Sentence(
        doc_id=0,
        sent_id=0,
        tokens=["Experience", "with", "machine", "learning", "and", "Python", "."],
        tags=["O", "O", "B-KNOW", "I-KNOW", "O", "B-KNOW", "O"],
        source="tech",
    )
    assert s[3].tags == ["B-SKILL", "I-SKILL", "I-SKILL", "O", "O"]  # overlap: longer SKILL kept
    assert [x.sent_id for x in s] == list(range(6))


def test_subsample_deterministic_and_size():
    s = load_split("train", path=FIXTURE)
    a = [x.sent_id for x in subsample(s, 3, 13)]
    assert a == [x.sent_id for x in subsample(s, 3, 13)]
    assert len(a) == 3 and len(set(a)) == 3


def test_subsample_larger_than_pool_returns_all():
    s = load_split("train", path=FIXTURE)
    assert len(subsample(s, 100, 13)) == 6


def test_find_duplicates_case_insensitive():  # Review Focus 4
    s = load_split("train", path=FIXTURE)
    a, b = s[:3], s[3:]
    assert find_duplicates(a, b) == {5}  # "we OFFER a great salary ." == sentence 2
