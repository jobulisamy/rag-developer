import pytest
from langchain_core.documents import Document
from ingestion.chunker import chunk_recursive, chunk_semantic

LONG_DOC = Document(
    page_content="word " * 300,
    metadata={"source": "test.md"},
)

MARKDOWN_DOC = Document(
    page_content=(
        "# Section One\n\nContent of section one.\n\n"
        "## Subsection\n\nSubsection content.\n\n"
        "# Section Two\n\nContent of section two."
    ),
    metadata={"source": "test.md"},
)


def test_chunk_recursive_splits_large_document():
    chunks = chunk_recursive([LONG_DOC], chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1


def test_chunk_recursive_respects_chunk_size():
    chunks = chunk_recursive([LONG_DOC], chunk_size=100, chunk_overlap=0)
    for chunk in chunks:
        assert len(chunk.page_content) <= 110  # allow small overage at word boundary


def test_chunk_recursive_preserves_source_metadata():
    chunks = chunk_recursive([LONG_DOC], chunk_size=100, chunk_overlap=10)
    assert all(c.metadata.get("source") == "test.md" for c in chunks)


def test_chunk_semantic_splits_on_markdown_headers():
    chunks = chunk_semantic([MARKDOWN_DOC])
    assert len(chunks) >= 2


def test_chunk_semantic_preserves_source_metadata():
    chunks = chunk_semantic([MARKDOWN_DOC])
    assert all("source" in c.metadata for c in chunks)


def test_chunk_recursive_empty_input_returns_empty():
    assert chunk_recursive([], chunk_size=512, chunk_overlap=50) == []


def test_chunk_semantic_empty_input_returns_empty():
    assert chunk_semantic([]) == []
