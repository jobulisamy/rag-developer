import pytest
from pathlib import Path
from langchain_core.documents import Document
from ingestion.loader import load_documents


def test_load_empty_directory_returns_empty_list(tmp_path):
    docs = load_documents(str(tmp_path))
    assert docs == []


def test_load_markdown_file_returns_documents(tmp_path):
    md = tmp_path / "guide.md"
    md.write_text("# CUDA Threads\n\nA thread is the basic unit of execution.")
    docs = load_documents(str(tmp_path))
    assert len(docs) >= 1
    assert any("CUDA" in d.page_content for d in docs)


def test_loaded_documents_have_source_metadata(tmp_path):
    md = tmp_path / "sample.md"
    md.write_text("# Section\n\nContent here.")
    docs = load_documents(str(tmp_path))
    for doc in docs:
        assert "source" in doc.metadata


def test_load_documents_returns_list_of_document_objects(tmp_path):
    md = tmp_path / "file.md"
    md.write_text("Some content.")
    docs = load_documents(str(tmp_path))
    assert all(isinstance(d, Document) for d in docs)
