from pathlib import Path

from skillspan_nlp import io
from skillspan_nlp.data import load_split
from skillspan_nlp.experiments import curve_jobs, run_curve, run_full, run_grid

FIXTURE = str(Path(__file__).parent / "fixtures" / "mini_skillspan.jsonl")


class FakeTrain:
    def __init__(self):
        self.calls = []

    def __call__(self, model_name, train, val, lr, epochs, seed, out_dir, min_steps=0):
        self.calls.append({"model": model_name, "lr": lr, "seed": seed, "n_train": len(train), "min_steps": min_steps,
                           "train_ids": [s.sent_id for s in train]})
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {"best_val_f1": lr * 1000, "best_epoch": 2, "train_seconds": 1.0, "out_dir": out_dir}


def fake_predict(model_dir, sents):
    return [list(s.tags) for s in sents]  # perfect predictions


def data():
    s = load_split("train", path=FIXTURE)
    return s, s, s


def test_grid_runs_all_lrs_and_picks_best(tmp_path):
    tr, va, _ = data()
    fake = FakeTrain()
    rows = run_grid("bert", tr, va, tmp_path / "grid.json", tmp_path / "ck", train_fn=fake)
    assert sorted(r["lr"] for r in rows) == [2e-5, 3e-5, 5e-5]
    assert all(c["model"] == "google-bert/bert-base-cased" for c in fake.calls)


def test_grid_resumes(tmp_path):  # Review Focus 5
    tr, va, _ = data()
    p = tmp_path / "grid.json"
    io.write_json(p, [{"model": "bert", "lr": 2e-5, "best_val_f1": 0.1, "best_epoch": 1, "train_seconds": 1}])
    fake = FakeTrain()
    rows = run_grid("bert", tr, va, p, tmp_path / "ck", train_fn=fake)
    assert [c["lr"] for c in fake.calls] == [3e-5, 5e-5]
    assert len(rows) == 3 and len(io.read_json(p)) == 3


def test_grid_keeps_other_models_rows(tmp_path):
    tr, va, _ = data()
    p = tmp_path / "grid.json"
    run_grid("bert", tr, va, p, tmp_path / "ck", train_fn=FakeTrain())
    run_grid("jobbert", tr, va, p, tmp_path / "ck", train_fn=FakeTrain())
    assert len(io.read_json(p)) == 6


def test_full_writes_predictions_and_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILLSPAN_RESULTS", str(tmp_path / "res"))
    tr, va, te = data()
    m = run_full("jobbert", 3e-5, tr, va, te, tmp_path / "ck", train_fn=FakeTrain(), predict_fn=fake_predict)
    assert m["test"]["strict"]["micro"]["f1"] == 1.0
    rows = io.read_jsonl(tmp_path / "res" / "predictions" / "jobbert__test.jsonl")
    assert len(rows) == len(te) and rows[0]["sent_id"] == te[0].sent_id
    assert io.read_json(tmp_path / "res" / "metrics" / "finetune_full.json")["jobbert"]["lr"] == 3e-5


def test_curve_jobs_seeds():
    jobs = curve_jobs([100, 500, 1000])
    assert jobs == [(100, 13), (100, 42), (100, 2027), (500, 13), (500, 42), (500, 2027), (1000, 42)]


def test_curve_resumes_and_same_subsets_across_models(tmp_path):  # Review Focus 5
    tr, va, te = data()
    p = tmp_path / "curve.json"
    fb, fj = FakeTrain(), FakeTrain()
    run_curve("bert", 5e-5, tr, va, te, p, tmp_path / "ck", sizes=[3], train_fn=fb, predict_fn=fake_predict)
    run_curve("jobbert", 3e-5, tr, va, te, p, tmp_path / "ck", sizes=[3], train_fn=fj, predict_fn=fake_predict)
    assert [c["train_ids"] for c in fb.calls] == [c["train_ids"] for c in fj.calls]
    again = FakeTrain()
    run_curve("bert", 5e-5, tr, va, te, p, tmp_path / "ck", sizes=[3], train_fn=again, predict_fn=fake_predict)
    assert again.calls == []
    rows = io.read_json(p)
    assert len(rows) == 6 and {"model", "size", "seed", "val_f1", "test_f1_strict", "test_f1_partial"} <= set(rows[0])


def test_only_the_curve_asks_for_minimum_steps(tmp_path):
    tr, va, te = data()
    curve, grid = FakeTrain(), FakeTrain()
    run_curve("bert", 5e-5, tr, va, te, tmp_path / "c.json", tmp_path / "ck", sizes=[3],
              train_fn=curve, predict_fn=fake_predict)
    run_grid("bert", tr, va, tmp_path / "g.json", tmp_path / "ck", train_fn=grid)
    assert {c["min_steps"] for c in curve.calls} == {300}
    assert {c["min_steps"] for c in grid.calls} == {0}
