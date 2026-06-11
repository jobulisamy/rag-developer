import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from ingestion.embedder import get_embeddings, CHROMA_PERSIST_DIR, PINECONE_INDEX_NAME


def test_get_embeddings_openai_returns_openai_instance():
    from langchain_openai import OpenAIEmbeddings
    emb = get_embeddings("openai")
    assert isinstance(emb, OpenAIEmbeddings)


def test_get_embeddings_huggingface_returns_hf_instance():
    from langchain_huggingface import HuggingFaceEmbeddings
    emb = get_embeddings("huggingface")
    assert isinstance(emb, HuggingFaceEmbeddings)


def test_get_embeddings_unknown_raises_value_error():
    with pytest.raises(ValueError, match="Unknown embedding model"):
        get_embeddings("unknown_model")


def test_upsert_to_chroma_calls_from_documents(tmp_path):
    docs = [Document(page_content="CUDA thread block content.", metadata={"source": "test.md"})]
    with patch("ingestion.embedder.Chroma") as mock_chroma, \
         patch("ingestion.embedder.get_embeddings") as mock_emb:
        mock_chroma.from_documents.return_value = MagicMock()
        mock_emb.return_value = MagicMock()
        from ingestion.embedder import upsert_to_chroma
        result = upsert_to_chroma(docs, embedding_model="openai")
        mock_chroma.from_documents.assert_called_once()
        call_kwargs = mock_chroma.from_documents.call_args.kwargs
        assert call_kwargs["persist_directory"] == CHROMA_PERSIST_DIR


def test_pinecone_index_name_constant():
    assert PINECONE_INDEX_NAME == "cuda-docs-index"
