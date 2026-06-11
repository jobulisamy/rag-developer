import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from retrieval.reranker import rerank

DOCS = [
    Document(page_content="CUDA threads are the basic unit of parallel execution.", metadata={}),
    Document(page_content="Python is an interpreted programming language.", metadata={}),
    Document(page_content="Thread blocks group threads sharing the same shared memory.", metadata={}),
    Document(page_content="Warp schedulers dispatch instructions to groups of 32 threads.", metadata={}),
]


def _mock_scores(scores):
    mock_model = MagicMock()
    mock_model.predict.return_value = scores
    return mock_model


def test_rerank_returns_top_k_documents():
    with patch("retrieval.reranker._get_model", return_value=_mock_scores([0.9, 0.1, 0.8, 0.5])):
        result = rerank("CUDA thread", DOCS, top_k=2)
    assert len(result) == 2


def test_rerank_orders_by_score_descending():
    with patch("retrieval.reranker._get_model", return_value=_mock_scores([0.9, 0.1, 0.8, 0.5])):
        result = rerank("CUDA thread", DOCS, top_k=3)
    assert result[0].page_content == DOCS[0].page_content
    assert result[1].page_content == DOCS[2].page_content


def test_rerank_top_k_larger_than_docs_returns_all():
    with patch("retrieval.reranker._get_model", return_value=_mock_scores([0.5, 0.3, 0.9, 0.7])):
        result = rerank("CUDA", DOCS, top_k=10)
    assert len(result) == len(DOCS)


def test_rerank_calls_predict_with_query_doc_pairs():
    mock_model = _mock_scores([0.1, 0.2, 0.3, 0.4])
    with patch("retrieval.reranker._get_model", return_value=mock_model):
        rerank("my query", DOCS, top_k=2)
    call_args = mock_model.predict.call_args[0][0]
    assert all(pair[0] == "my query" for pair in call_args)
    assert len(call_args) == len(DOCS)
