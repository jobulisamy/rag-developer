import pytest
from unittest.mock import patch, MagicMock
from retrieval.retriever import get_retriever


def test_get_retriever_invalid_type_raises():
    with pytest.raises(ValueError, match="Unknown retriever type"):
        get_retriever(retriever_type="invalid_backend")


def test_get_chroma_retriever_calls_as_retriever_with_k():
    with patch("retrieval.retriever.Chroma") as mock_chroma, \
         patch("retrieval.retriever.get_embeddings"):
        mock_vs = MagicMock()
        mock_chroma.return_value = mock_vs
        mock_vs.as_retriever.return_value = MagicMock()

        from retrieval.retriever import get_chroma_retriever
        get_chroma_retriever(k=7)

        mock_vs.as_retriever.assert_called_once_with(search_kwargs={"k": 7})


def test_get_retriever_returns_chroma_when_specified():
    with patch("retrieval.retriever.get_chroma_retriever") as mock_chroma_fn:
        mock_chroma_fn.return_value = MagicMock()
        from retrieval.retriever import get_retriever
        get_retriever(retriever_type="chroma", k=5)
        mock_chroma_fn.assert_called_once_with(k=5)


def test_get_retriever_returns_pinecone_when_specified():
    with patch("retrieval.retriever.get_pinecone_retriever") as mock_pc_fn:
        mock_pc_fn.return_value = MagicMock()
        from retrieval.retriever import get_retriever
        get_retriever(retriever_type="pinecone", k=5)
        mock_pc_fn.assert_called_once_with(k=5)
