import json
from pathlib import Path

import pytest

from rag_eval.evaluate import _percentile, evaluate, load_dataset


def test_load_dataset_validates(tmp_path: Path):
    good = tmp_path / "ok.jsonl"
    good.write_text('{"question": "q", "answer": "a", "source": "s.md"}\n# comment\n\n')
    assert len(load_dataset(good)) == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"question": "q"}\n')
    with pytest.raises(ValueError, match="missing key"):
        load_dataset(bad)
    with pytest.raises(ValueError, match="no examples"):
        empty = tmp_path / "empty.jsonl"
        empty.write_text("")
        load_dataset(empty)


def test_percentile():
    assert _percentile([], 0.5) == 0.0
    assert _percentile([10.0], 0.95) == 10.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5


def test_evaluate_tiny_dataset(pipeline):
    dataset = [
        {
            "question": "What is the per diem for international travel?",
            "answer": "75 USD",
            "source": "travel-policy.md",
        },
        {
            "question": "Which HTTP status code is returned when rate limited?",
            "answer": "429",
            "source": "api-rate-limits.md",
        },
        {
            "question": "What is the capital of France?",  # not in corpus -> expected miss
            "answer": "Paris",
            "source": "geography.md",
        },
    ]
    result = evaluate(pipeline, dataset, top_k=3)
    assert result.n == 3
    assert result.generation_provider == "extractive"
    assert result.hit_at_1 == pytest.approx(2 / 3, abs=1e-3)
    assert result.hit_at_3 == pytest.approx(2 / 3, abs=1e-3)
    assert result.mrr == pytest.approx(2 / 3, abs=1e-3)
    assert 0 <= result.answer_match_rate <= 1
    assert result.latency_p95_ms >= result.latency_p50_ms > 0
    assert result.rows[2].rank is None
    assert result.rows[0].answer_match is True

    table = result.markdown_table()
    assert "| Retrieval hit@1 | 0.667 |" in table
    as_json = json.loads(json.dumps(result.to_dict()))
    assert as_json["version"] and len(as_json["rows"]) == 3
