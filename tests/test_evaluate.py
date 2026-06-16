import pytest
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document


def test_load_test_suite_returns_list_of_dicts(tmp_path, monkeypatch):
    suite = [{"question": "What is a thread?", "answer": "A thread is the smallest unit."}]
    suite_path = tmp_path / "test_suite.json"
    suite_path.write_text(json.dumps(suite))

    monkeypatch.setattr("eval.evaluate.TEST_SUITE_PATH", suite_path)
    from eval.evaluate import load_test_suite
    result = load_test_suite()
    assert result == suite


def test_compute_precision_at_5_full_hit():
    from eval.evaluate import compute_precision_at_5
    docs = [Document(page_content="The answer is 42.", metadata={}) for _ in range(5)]
    score = compute_precision_at_5(docs, "The answer is 42")
    assert score == 1.0


def test_compute_precision_at_5_no_hit():
    from eval.evaluate import compute_precision_at_5
    docs = [Document(page_content="Unrelated content.", metadata={}) for _ in range(5)]
    score = compute_precision_at_5(docs, "specific answer")
    assert score == 0.0


def test_compute_precision_at_5_empty_docs():
    from eval.evaluate import compute_precision_at_5
    assert compute_precision_at_5([], "any answer") == 0.0


def test_llm_judge_returns_float_between_0_and_1():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="0.85")
    with patch("eval.evaluate.ChatOpenAI", return_value=mock_llm):
        from eval.evaluate import llm_judge
        score = llm_judge("What is a warp?", "A warp is 32 threads.", "context text", "faithfulness")
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(0.85)
