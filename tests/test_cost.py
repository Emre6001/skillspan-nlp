import pytest

from skillspan_nlp.cost import cost_per_1k_ads, sents_per_ad, time_throughput
from skillspan_nlp.data import Sentence


def _sent(i, doc):
    return Sentence(sent_id=i, doc_id=doc, source="tech", tokens=["a"], tags=["O"])


def test_cost_per_1k_ads_hand_computed():
    # 1,000 ads x 50 sentences = 50,000 sentences at 10/s = 5,000 s = 1.3889 h
    # 1.3889 h x 2 units/h x $0.10 = $0.2778
    assert cost_per_1k_ads(10.0, 50.0, 2.0, 0.10) == pytest.approx(5000 / 3600 * 2 * 0.10)


def test_cost_scales_inversely_with_speed():
    assert cost_per_1k_ads(20.0, 50.0, 2.0, 0.10) == pytest.approx(cost_per_1k_ads(10.0, 50.0, 2.0, 0.10) / 2)


def test_cost_rejects_zero_speed():
    with pytest.raises(ValueError):
        cost_per_1k_ads(0.0, 50.0, 2.0, 0.10)


def test_sents_per_ad_counts_documents_per_source():
    # doc ids are only unique within a source, so (source, doc_id) defines an ad
    sents = [_sent(0, 1), _sent(1, 1), _sent(2, 2)]
    sents.append(Sentence(sent_id=3, doc_id=1, source="house", tokens=["a"], tags=["O"]))
    assert sents_per_ad(sents) == pytest.approx(4 / 3)


def test_time_throughput_sees_every_sentence_once_after_warmup():
    sents = [_sent(i, 0) for i in range(50)]
    calls = []

    def predict(batch):
        calls.append([s.sent_id for s in batch])
        return [["O"] for _ in batch]

    res = time_throughput(predict, sents, warmup=5)
    assert calls[0] == [0, 1, 2, 3, 4]  # warm-up, not timed
    assert calls[1] == list(range(50))  # timed: all sentences in one call
    assert res["n"] == 50 and res["seconds"] > 0
    assert res["sent_per_s"] == pytest.approx(50 / res["seconds"])


def test_time_throughput_checks_output_length():
    with pytest.raises(ValueError):
        time_throughput(lambda batch: [], [_sent(0, 0)], warmup=0)


@pytest.mark.parametrize("method", ["crf", "qwen_k10", "nuextract_k10"])
def test_timing_script_dry_run(method):
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_timing.py"
    out = subprocess.run([sys.executable, str(script), "--method", method, "--dry-run"],
                         capture_output=True, text=True, check=True).stdout
    assert out.startswith(f"{method}: ") and "sentences/s" in out
