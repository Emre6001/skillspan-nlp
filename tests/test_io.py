from skillspan_nlp import io


def test_append_and_done_ids(tmp_path):
    p = tmp_path / "preds.jsonl"
    io.append_jsonl(p, {"sent_id": 3, "tags": ["O"]})
    io.append_jsonl(p, {"sent_id": 7, "tags": ["B-KNOW"]})
    assert io.done_ids(p) == {3, 7}
    assert io.read_jsonl(p)[1] == {"sent_id": 7, "tags": ["B-KNOW"]}


def test_read_missing_file_is_empty(tmp_path):
    assert io.read_jsonl(tmp_path / "nope.jsonl") == []
    assert io.done_ids(tmp_path / "nope.jsonl") == set()


def test_write_jsonl_overwrites_and_creates_dirs(tmp_path):
    p = tmp_path / "a" / "b.jsonl"
    io.write_jsonl(p, [{"x": 1}, {"x": 2}])
    io.write_jsonl(p, [{"x": 3}])
    assert io.read_jsonl(p) == [{"x": 3}]


def test_json_roundtrip(tmp_path):
    p = tmp_path / "m" / "metrics.json"
    io.write_json(p, {"f1": 0.5})
    assert io.read_json(p) == {"f1": 0.5}


def test_results_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILLSPAN_RESULTS", str(tmp_path))
    assert io.results_dir() == tmp_path
