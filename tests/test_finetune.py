from pathlib import Path

import pytest

from skillspan_nlp.data import Sentence, load_split
from skillspan_nlp.finetune import LABELS, align_labels, predict_tagger, train_tagger

FIXTURE = str(Path(__file__).parent / "fixtures" / "mini_skillspan.jsonl")
TINY = "hf-internal-testing/tiny-random-bert"


def test_labels_order():
    assert LABELS == ["O", "B-SKILL", "I-SKILL", "B-KNOW", "I-KNOW"]


def test_align_first_subtoken_only():
    assert align_labels([None, 0, 0, 1, None], ["B-SKILL", "O"]) == [-100, 1, -100, 0, -100]


def test_align_words_missing_after_truncation():
    # word 2 was truncated away: it simply has no position
    assert align_labels([None, 0, 1, None], ["B-KNOW", "I-KNOW", "O"]) == [-100, 3, 4, -100]


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    d = tmp_path_factory.mktemp("tiny")
    tok = AutoTokenizer.from_pretrained(TINY)
    model = AutoModelForTokenClassification.from_pretrained(
        TINY, num_labels=len(LABELS), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
    )
    tok.save_pretrained(d)
    model.save_pretrained(d)
    return str(d)


@pytest.mark.slow
def test_predict_length_matches_words_even_when_truncated(tiny_dir):  # Review Focus 2
    long = Sentence(0, 0, ["word"] * 300, ["O"] * 300, "tech")
    short = Sentence(0, 1, ["Python", "rocks"], ["B-KNOW", "O"], "tech")
    out = predict_tagger(tiny_dir, [long, short])
    assert len(out[0]) == 300 and set(out[0][200:]) == {"O"}
    assert len(out[1]) == 2 and all(t in LABELS for t in out[1])


@pytest.mark.slow
def test_train_tiny_runs(tmp_path):
    fx = load_split("train", path=FIXTURE)
    r = train_tagger(TINY, fx, fx, 5e-5, 1, 42, str(tmp_path / "out"))
    assert 0.0 <= r["best_val_f1"] <= 1.0
    assert r["best_epoch"] == 1 and r["train_seconds"] > 0
    preds = predict_tagger(r["out_dir"], fx)
    assert [len(p) for p in preds] == [len(s.tokens) for s in fx]


@pytest.mark.slow
def test_training_checkpoints_stay_out_of_out_dir(tmp_path, monkeypatch):
    # out_dir may be on Google Drive, where deleted checkpoints fill the trash (and the quota)
    import transformers

    seen = []
    real = transformers.TrainingArguments
    monkeypatch.setattr(transformers, "TrainingArguments",
                        lambda **kw: (seen.append(Path(kw["output_dir"])), real(**kw))[1])
    fx = load_split("train", path=FIXTURE)
    out = tmp_path / "out"
    train_tagger(TINY, fx, fx, 5e-5, 1, 42, str(out))
    assert out not in seen[0].parents
    assert not seen[0].exists()  # cleaned up


def test_lengthened_steps():
    from skillspan_nlp.finetune import lengthened_steps

    # 5 epochs of batch 16: 100 -> 35 steps, 250 -> 80, 500 -> 160, 1000 -> 315, 4800 -> 1500
    assert [lengthened_steps(n, 16, 5, 300) for n in (100, 250, 500)] == [300, 300, 300]
    assert [lengthened_steps(n, 16, 5, 300) for n in (1000, 2000, 4800)] == [None, None, None]
    assert lengthened_steps(100, 16, 5, 0) is None  # grid and full runs: unchanged


@pytest.mark.slow
def test_lengthened_run_trains_all_steps_with_five_checks(tmp_path, monkeypatch):
    import transformers

    trainers = []
    real = transformers.Trainer

    def spy(**kw):
        trainers.append(real(**kw))
        return trainers[-1]

    monkeypatch.setattr(transformers, "Trainer", spy)
    fx = load_split("train", path=FIXTURE)
    # lr=0: validation F1 never improves, so early stopping would end the run if it were on
    r = train_tagger(TINY, fx, fx, 0.0, 5, 42, str(tmp_path / "out"), min_steps=20)
    state = trainers[0].state
    assert state.global_step == 20
    assert [h["step"] for h in state.log_history if "eval_f1" in h] == [4, 8, 12, 16, 20]
    assert [len(p) for p in predict_tagger(r["out_dir"], fx)] == [len(s.tokens) for s in fx]
