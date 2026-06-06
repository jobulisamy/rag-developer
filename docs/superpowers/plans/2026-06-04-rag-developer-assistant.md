# RAG Developer Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an end-to-end RAG pipeline over NVIDIA CUDA documentation, exposed as a FastAPI service with session memory, ChromaDB/Pinecone vector stores, and an evaluation harness.

**Architecture:** Documents are loaded, chunked, and embedded into ChromaDB (local) and optionally Pinecone (cloud). A `ConversationalRetrievalChain` wraps the retriever with per-session `ConversationBufferMemory`. FastAPI exposes `/chat`, `/session/{id}`, and `/health` endpoints with optional SSE streaming.

**Tech Stack:** LangChain 0.2+, langchain-openai, langchain-chroma, langchain-pinecone, langchain-huggingface, ChromaDB, Pinecone, FastAPI, pytest, python-dotenv

---

## File Map

| File | Responsibility |
|---|---|
| `config.py` | Load all env vars via dotenv; single source of truth for settings |
| `ingestion/loader.py` | Load PDFs and markdown files into `Document` objects |
| `ingestion/chunker.py` | Recursive character splitting + semantic (markdown-header) splitting |
| `ingestion/embedder.py` | Select embedding model; upsert chunks to ChromaDB and Pinecone |
| `retrieval/retriever.py` | Factory returning a `VectorStoreRetriever` for chroma or pinecone |
| `retrieval/reranker.py` | Cross-encoder reranking of retrieved docs |
| `agent/memory.py` | In-process session store: create, fetch, expire, delete memories |
| `agent/chain.py` | Build `ConversationalRetrievalChain` bound to a session's memory |
| `api/main.py` | FastAPI app: `/chat` (sync + streaming), `/session/{id}`, `/health` |
| `eval/test_suite.json` | 5-entry sample Q&A (expand to 150 with real CUDA docs) |
| `eval/evaluate.py` | CLI: precision@5, faithfulness, relevance; saves timestamped CSV |
| `tests/conftest.py` | Set dummy env vars so tests never need real API keys |
| `pyproject.toml` | pytest pythonpath config so root packages resolve |

---

## Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `pyproject.toml`
- Create: `config.py`
- Create: `tests/conftest.py`
- Create: `ingestion/__init__.py`, `retrieval/__init__.py`, `agent/__init__.py`, `api/__init__.py`, `eval/__init__.py`, `tests/__init__.py`
- Create: `data/docs/.gitkeep`, `eval/results/.gitkeep`

- [ ] **Step 1: Create requirements.txt**

```
langchain>=0.2.0
langchain-community>=0.2.0
langchain-openai>=0.1.0
langchain-huggingface>=0.0.3
langchain-chroma>=0.1.0
langchain-pinecone>=0.1.0
langchain-text-splitters>=0.2.0
chromadb>=0.5.0
pinecone>=3.2.0
fastapi>=0.111.0
uvicorn[standard]>=0.30.0
python-dotenv>=1.0.0
openai>=1.30.0
sentence-transformers>=3.0.0
pypdf>=4.0.0
unstructured[md]>=0.14.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
httpx>=0.27.0
pandas>=2.0.0
```

- [ ] **Step 2: Create .env.example**

```
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=...
EMBEDDING_MODEL=openai
RETRIEVER_TYPE=chroma
CHUNK_SIZE=512
CHUNK_OVERLAP=50
LLM_MODEL=gpt-4o-mini
SESSION_TTL=1800
```

- [ ] **Step 3: Create pyproject.toml**

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
asyncio_mode = "auto"
```

- [ ] **Step 4: Create config.py**

```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]
PINECONE_API_KEY: str = os.environ.get("PINECONE_API_KEY", "")
EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "openai")
RETRIEVER_TYPE: str = os.environ.get("RETRIEVER_TYPE", "chroma")
CHUNK_SIZE: int = int(os.environ.get("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.environ.get("CHUNK_OVERLAP", "50"))
LLM_MODEL: str = os.environ.get("LLM_MODEL", "gpt-4o-mini")
SESSION_TTL: int = int(os.environ.get("SESSION_TTL", "1800"))
```

- [ ] **Step 5: Create tests/conftest.py**

```python
import os

os.environ.setdefault("OPENAI_API_KEY", "test-key-openai")
os.environ.setdefault("PINECONE_API_KEY", "test-key-pinecone")
os.environ.setdefault("EMBEDDING_MODEL", "openai")
os.environ.setdefault("RETRIEVER_TYPE", "chroma")
os.environ.setdefault("CHUNK_SIZE", "512")
os.environ.setdefault("CHUNK_OVERLAP", "50")
os.environ.setdefault("LLM_MODEL", "gpt-4o-mini")
os.environ.setdefault("SESSION_TTL", "1800")
```

- [ ] **Step 6: Create all empty __init__.py files and .gitkeep files**

```bash
touch ingestion/__init__.py retrieval/__init__.py agent/__init__.py \
      api/__init__.py eval/__init__.py tests/__init__.py \
      data/docs/.gitkeep eval/results/.gitkeep
mkdir -p ingestion retrieval agent api eval tests data/docs eval/results notebooks
```

- [ ] **Step 7: Install dependencies**

```bash
pip install -r requirements.txt
```

- [ ] **Step 8: Verify config imports cleanly**

```bash
python -c "import config; print(config.LLM_MODEL)"
```
Expected output: `gpt-4o-mini`

- [ ] **Step 9: Commit**

```bash
git add requirements.txt .env.example pyproject.toml config.py \
        ingestion/__init__.py retrieval/__init__.py agent/__init__.py \
        api/__init__.py eval/__init__.py tests/__init__.py tests/conftest.py \
        data/docs/.gitkeep eval/results/.gitkeep
git commit -m "chore: scaffold project structure, config, and dependencies"
```

---

## Task 2: Document Loader

**Files:**
- Create: `ingestion/loader.py`
- Create: `tests/test_loader.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_loader.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_loader.py -v
```
Expected: `ImportError: cannot import name 'load_documents' from 'ingestion.loader'`

- [ ] **Step 3: Implement ingestion/loader.py**

```python
import logging
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def load_documents(docs_dir: str = "data/docs") -> list[Document]:
    docs: list[Document] = []
    path = Path(docs_dir)

    for pdf_file in sorted(path.glob("**/*.pdf")):
        loader = PyPDFLoader(str(pdf_file))
        loaded = loader.load()
        docs.extend(loaded)
        logger.info("Loaded %d pages from %s", len(loaded), pdf_file)

    for md_file in sorted(path.glob("**/*.md")):
        loader = UnstructuredMarkdownLoader(str(md_file))
        loaded = loader.load()
        docs.extend(loaded)
        logger.info("Loaded %d chunks from %s", len(loaded), md_file)

    logger.info("Total documents loaded: %d", len(docs))
    return docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = load_documents()
    print(f"Loaded {len(result)} documents")
    if result:
        print(f"First doc preview:\n{result[0].page_content[:300]}")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_loader.py -v
```
Expected: 4 tests PASSED

- [ ] **Step 5: Commit**

```bash
git add ingestion/loader.py tests/test_loader.py
git commit -m "feat: add document loader for PDF and markdown files"
```

---

## Task 3: Document Chunker

**Files:**
- Create: `ingestion/chunker.py`
- Create: `tests/test_chunker.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_chunker.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_chunker.py -v
```
Expected: `ImportError: cannot import name 'chunk_recursive' from 'ingestion.chunker'`

- [ ] **Step 3: Implement ingestion/chunker.py**

```python
import logging
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

logger = logging.getLogger(__name__)

_HEADERS_TO_SPLIT_ON = [
    ("#", "header1"),
    ("##", "header2"),
    ("###", "header3"),
]


def chunk_recursive(
    docs: list[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[Document]:
    if not docs:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info(
        "Recursive split: %d docs → %d chunks (size=%d, overlap=%d)",
        len(docs), len(chunks), chunk_size, chunk_overlap,
    )
    return chunks


def chunk_semantic(docs: list[Document]) -> list[Document]:
    if not docs:
        return []
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    chunks: list[Document] = []
    for doc in docs:
        splits = splitter.split_text(doc.page_content)
        for split in splits:
            split.metadata.update(doc.metadata)
            chunks.append(split)
    logger.info("Semantic split: %d docs → %d chunks", len(docs), len(chunks))
    return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from ingestion.loader import load_documents
    raw_docs = load_documents()
    recursive_chunks = chunk_recursive(raw_docs)
    semantic_chunks = chunk_semantic(raw_docs)
    print(f"Recursive chunks: {len(recursive_chunks)}")
    print(f"Semantic chunks:  {len(semantic_chunks)}")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_chunker.py -v
```
Expected: 7 tests PASSED

- [ ] **Step 5: Commit**

```bash
git add ingestion/chunker.py tests/test_chunker.py
git commit -m "feat: add recursive and semantic document chunkers"
```

---

## Task 4: Embedding + Vector Store Upsert

**Files:**
- Create: `ingestion/embedder.py`
- Create: `tests/test_embedder.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_embedder.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_embedder.py -v
```
Expected: `ImportError: cannot import name 'get_embeddings' from 'ingestion.embedder'`

- [ ] **Step 3: Implement ingestion/embedder.py**

```python
import logging
import os
import time
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)

CHROMA_PERSIST_DIR = "./chroma_db"
PINECONE_INDEX_NAME = "cuda-docs-index"


def get_embeddings(model: str = "openai"):
    if model == "openai":
        return OpenAIEmbeddings(model="text-embedding-3-small")
    if model == "huggingface":
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    raise ValueError(f"Unknown embedding model: {model!r}")


def upsert_to_chroma(
    chunks: list[Document],
    embedding_model: str = "openai",
) -> Chroma:
    embeddings = get_embeddings(embedding_model)
    start = time.time()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    ms = (time.time() - start) * 1000
    logger.info(
        "ChromaDB upsert: %d chunks, model=%s, latency=%.0fms",
        len(chunks), embedding_model, ms,
    )
    return vectorstore


def upsert_to_pinecone(
    chunks: list[Document],
    embedding_model: str = "openai",
) -> PineconeVectorStore:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    embeddings = get_embeddings(embedding_model)
    dim = 1536 if embedding_model == "openai" else 384

    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    start = time.time()
    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
    )
    ms = (time.time() - start) * 1000
    logger.info(
        "Pinecone upsert: %d chunks, model=%s, latency=%.0fms",
        len(chunks), embedding_model, ms,
    )
    return vectorstore


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from ingestion.loader import load_documents
    from ingestion.chunker import chunk_recursive
    import config
    raw = load_documents()
    chunks = chunk_recursive(raw, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    print(f"Upserting {len(chunks)} chunks to ChromaDB...")
    upsert_to_chroma(chunks, embedding_model=config.EMBEDDING_MODEL)
    print("Done.")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_embedder.py -v
```
Expected: 5 tests PASSED

- [ ] **Step 5: Commit**

```bash
git add ingestion/embedder.py tests/test_embedder.py
git commit -m "feat: add embedding model selection and vector store upsert"
```

---

## Task 5: Retriever Factory

**Files:**
- Create: `retrieval/retriever.py`
- Create: `tests/test_retriever.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_retriever.py`:

```python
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


def test_get_retriever_returns_chroma_by_default(monkeypatch):
    monkeypatch.setenv("RETRIEVER_TYPE", "chroma")
    with patch("retrieval.retriever.get_chroma_retriever") as mock_chroma_fn:
        mock_chroma_fn.return_value = MagicMock()
        import importlib, retrieval.retriever as rr
        importlib.reload(rr)
        rr.get_retriever(retriever_type="chroma", k=5)
        mock_chroma_fn.assert_called_once_with(k=5)


def test_get_retriever_returns_pinecone_when_specified():
    with patch("retrieval.retriever.get_pinecone_retriever") as mock_pc_fn:
        mock_pc_fn.return_value = MagicMock()
        from retrieval.retriever import get_retriever
        get_retriever(retriever_type="pinecone", k=5)
        mock_pc_fn.assert_called_once_with(k=5)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_retriever.py -v
```
Expected: `ImportError: cannot import name 'get_retriever' from 'retrieval.retriever'`

- [ ] **Step 3: Implement retrieval/retriever.py**

```python
import logging
from langchain_chroma import Chroma
from langchain_pinecone import PineconeVectorStore
from langchain_core.vectorstores import VectorStoreRetriever
from ingestion.embedder import CHROMA_PERSIST_DIR, PINECONE_INDEX_NAME, get_embeddings
import config

logger = logging.getLogger(__name__)


def get_chroma_retriever(k: int = 5) -> VectorStoreRetriever:
    embeddings = get_embeddings(config.EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
    )
    logger.info("ChromaDB retriever initialised (k=%d)", k)
    return vectorstore.as_retriever(search_kwargs={"k": k})


def get_pinecone_retriever(k: int = 5) -> VectorStoreRetriever:
    embeddings = get_embeddings(config.EMBEDDING_MODEL)
    vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
    )
    logger.info("Pinecone retriever initialised (k=%d)", k)
    return vectorstore.as_retriever(search_kwargs={"k": k})


def get_retriever(retriever_type: str | None = None, k: int = 5) -> VectorStoreRetriever:
    rtype = retriever_type or config.RETRIEVER_TYPE
    if rtype == "chroma":
        return get_chroma_retriever(k=k)
    if rtype == "pinecone":
        return get_pinecone_retriever(k=k)
    raise ValueError(f"Unknown retriever type: {rtype!r}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    retriever = get_retriever()
    results = retriever.invoke("What is a CUDA thread block?")
    print(f"Retrieved {len(results)} documents")
    for doc in results:
        print(f"  [{doc.metadata.get('source', '?')}] {doc.page_content[:120]}")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_retriever.py -v
```
Expected: 4 tests PASSED

- [ ] **Step 5: Commit**

```bash
git add retrieval/retriever.py tests/test_retriever.py
git commit -m "feat: add retriever factory for ChromaDB and Pinecone backends"
```

---

## Task 6: Cross-Encoder Reranker

**Files:**
- Create: `retrieval/reranker.py`
- Create: `tests/test_reranker.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_reranker.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_reranker.py -v
```
Expected: `ImportError: cannot import name 'rerank' from 'retrieval.reranker'`

- [ ] **Step 3: Implement retrieval/reranker.py**

```python
import logging
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        logger.info("Loading cross-encoder model %s", _MODEL_NAME)
        _model = CrossEncoder(_MODEL_NAME)
    return _model


def rerank(query: str, docs: list[Document], top_k: int = 5) -> list[Document]:
    model = _get_model()
    pairs = [(query, doc.page_content) for doc in docs]
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    result = [doc for _, doc in ranked[:top_k]]
    logger.info("Reranked %d docs → kept top %d", len(docs), len(result))
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from langchain_core.documents import Document
    sample_docs = [
        Document(page_content="CUDA threads are grouped into blocks.", metadata={}),
        Document(page_content="NumPy is a Python array library.", metadata={}),
        Document(page_content="A warp is 32 threads that execute in lockstep.", metadata={}),
    ]
    reranked = rerank("How are CUDA threads grouped?", sample_docs, top_k=2)
    for doc in reranked:
        print(doc.page_content)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_reranker.py -v
```
Expected: 4 tests PASSED

- [ ] **Step 5: Commit**

```bash
git add retrieval/reranker.py tests/test_reranker.py
git commit -m "feat: add cross-encoder reranker for retrieved documents"
```

---

## Task 7: Session Memory

**Files:**
- Create: `agent/memory.py`
- Create: `tests/test_memory.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_memory.py`:

```python
import pytest
import time
from langchain.memory import ConversationBufferMemory
from agent.memory import get_memory, delete_session, _sessions


def setup_function():
    _sessions.clear()


def test_get_memory_creates_new_session_on_first_call():
    mem = get_memory("sess-1")
    assert isinstance(mem, ConversationBufferMemory)
    assert "sess-1" in _sessions


def test_get_memory_returns_same_object_for_same_session():
    mem1 = get_memory("sess-2")
    mem2 = get_memory("sess-2")
    assert mem1 is mem2


def test_get_memory_different_sessions_have_different_memories():
    mem_a = get_memory("sess-a")
    mem_b = get_memory("sess-b")
    assert mem_a is not mem_b


def test_delete_session_removes_session_and_returns_true():
    get_memory("sess-del")
    assert delete_session("sess-del") is True
    assert "sess-del" not in _sessions


def test_delete_nonexistent_session_returns_false():
    assert delete_session("does-not-exist") is False


def test_expired_sessions_are_purged_on_next_access():
    get_memory("sess-expire")
    _sessions["sess-expire"]["last_access"] = time.time() - 1801
    get_memory("sess-trigger-purge")
    assert "sess-expire" not in _sessions
    assert "sess-trigger-purge" in _sessions


def test_get_memory_updates_last_access_time():
    get_memory("sess-ts")
    old_ts = _sessions["sess-ts"]["last_access"]
    time.sleep(0.01)
    get_memory("sess-ts")
    assert _sessions["sess-ts"]["last_access"] > old_ts
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_memory.py -v
```
Expected: `ImportError: cannot import name 'get_memory' from 'agent.memory'`

- [ ] **Step 3: Implement agent/memory.py**

```python
import time
import logging
from langchain.memory import ConversationBufferMemory
import config

logger = logging.getLogger(__name__)

_sessions: dict[str, dict] = {}


def _purge_expired(now: float) -> None:
    expired = [
        sid for sid, data in _sessions.items()
        if now - data["last_access"] > config.SESSION_TTL
    ]
    for sid in expired:
        del _sessions[sid]
        logger.info("Session %s expired and purged", sid)


def get_memory(session_id: str) -> ConversationBufferMemory:
    now = time.time()
    _purge_expired(now)

    if session_id not in _sessions:
        _sessions[session_id] = {
            "memory": ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer",
            ),
            "last_access": now,
        }
        logger.info("Created new session: %s", session_id)
    else:
        _sessions[session_id]["last_access"] = now

    return _sessions[session_id]["memory"]


def delete_session(session_id: str) -> bool:
    if session_id in _sessions:
        del _sessions[session_id]
        logger.info("Deleted session: %s", session_id)
        return True
    return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mem = get_memory("demo-session")
    print(f"Session count: {len(_sessions)}")
    print(f"Memory type: {type(mem).__name__}")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_memory.py -v
```
Expected: 7 tests PASSED

- [ ] **Step 5: Commit**

```bash
git add agent/memory.py tests/test_memory.py
git commit -m "feat: add per-session ConversationBufferMemory with TTL expiry"
```

---

## Task 8: RAG Chain

**Files:**
- Create: `agent/chain.py`
- Create: `tests/test_chain.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_chain.py`:

```python
import pytest
from unittest.mock import patch, MagicMock, call
from agent.memory import _sessions


def setup_function():
    _sessions.clear()


def test_build_chain_returns_conversational_retrieval_chain():
    with patch("agent.chain.ChatOpenAI") as mock_llm_cls, \
         patch("agent.chain.ConversationalRetrievalChain") as mock_chain_cls:
        mock_chain_cls.from_llm.return_value = MagicMock()
        mock_retriever = MagicMock()

        from agent.chain import build_chain
        chain = build_chain(mock_retriever, "test-sess")

        mock_chain_cls.from_llm.assert_called_once()
        assert chain is mock_chain_cls.from_llm.return_value


def test_build_chain_passes_session_memory():
    with patch("agent.chain.ChatOpenAI"), \
         patch("agent.chain.ConversationalRetrievalChain") as mock_chain_cls:
        mock_chain_cls.from_llm.return_value = MagicMock()
        mock_retriever = MagicMock()

        from agent.chain import build_chain
        from agent.memory import get_memory
        mem = get_memory("shared-sess")
        build_chain(mock_retriever, "shared-sess")

        kwargs = mock_chain_cls.from_llm.call_args.kwargs
        assert kwargs["memory"] is mem


def test_build_chain_passes_retriever():
    with patch("agent.chain.ChatOpenAI"), \
         patch("agent.chain.ConversationalRetrievalChain") as mock_chain_cls:
        mock_chain_cls.from_llm.return_value = MagicMock()
        mock_retriever = MagicMock()

        from agent.chain import build_chain
        build_chain(mock_retriever, "sess-retriever")

        kwargs = mock_chain_cls.from_llm.call_args.kwargs
        assert kwargs["retriever"] is mock_retriever


def test_build_chain_accepts_custom_llm():
    with patch("agent.chain.ConversationalRetrievalChain") as mock_chain_cls:
        mock_chain_cls.from_llm.return_value = MagicMock()
        mock_retriever = MagicMock()
        custom_llm = MagicMock()

        from agent.chain import build_chain
        build_chain(mock_retriever, "sess-custom-llm", llm=custom_llm)

        kwargs = mock_chain_cls.from_llm.call_args.kwargs
        assert kwargs["llm"] is custom_llm
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_chain.py -v
```
Expected: `ImportError: cannot import name 'build_chain' from 'agent.chain'`

- [ ] **Step 3: Implement agent/chain.py**

```python
import logging
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever
from agent.memory import get_memory
import config

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a developer assistant for NVIDIA CUDA documentation.
Answer the question using ONLY the retrieved context below.
If the context does not contain enough information, say:
"I don't have enough information in the documentation to answer that."
Cite the source document (filename or URL) for each factual claim.

Context:
{context}

Question: {question}
Answer:"""


def build_chain(
    retriever: VectorStoreRetriever,
    session_id: str,
    llm=None,
) -> ConversationalRetrievalChain:
    if llm is None:
        llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0, streaming=True)

    memory = get_memory(session_id)

    combine_docs_prompt = PromptTemplate(
        template=_SYSTEM_PROMPT,
        input_variables=["context", "question"],
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": combine_docs_prompt},
        return_source_documents=True,
        verbose=False,
    )
    logger.info("Built chain for session %s", session_id)
    return chain


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from retrieval.retriever import get_retriever
    retriever = get_retriever()
    chain = build_chain(retriever, "demo-session")
    result = chain.invoke({"question": "What is a CUDA warp?"})
    print(result["answer"])
    for doc in result.get("source_documents", []):
        print(f"  source: {doc.metadata.get('source', '?')}")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_chain.py -v
```
Expected: 4 tests PASSED

- [ ] **Step 5: Commit**

```bash
git add agent/chain.py tests/test_chain.py
git commit -m "feat: add ConversationalRetrievalChain with session memory and source citations"
```

---

## Task 9: FastAPI Service

**Files:**
- Create: `api/main.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_api.py`:

```python
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from agent.memory import _sessions


def setup_function():
    _sessions.clear()


@pytest.fixture()
def client():
    mock_retriever = MagicMock()
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = {
        "answer": "A CUDA warp is 32 threads executing in lockstep.",
        "source_documents": [
            MagicMock(metadata={"source": "cuda_programming_guide.pdf"}),
            MagicMock(metadata={"source": "cuda_programming_guide.pdf"}),
        ],
    }
    with patch("api.main.get_retriever", return_value=mock_retriever), \
         patch("api.main.build_chain", return_value=mock_chain):
        from api.main import app
        yield TestClient(app)


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_returns_answer_sources_latency(client):
    resp = client.post("/chat", json={
        "session_id": "s1",
        "query": "What is a CUDA warp?",
        "stream": False,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "A CUDA warp is 32 threads executing in lockstep."
    assert "cuda_programming_guide.pdf" in body["sources"]
    assert isinstance(body["latency_ms"], int)


def test_chat_deduplicates_sources(client):
    resp = client.post("/chat", json={"session_id": "s2", "query": "blocks?", "stream": False})
    assert resp.status_code == 200
    assert len(resp.json()["sources"]) == 1  # two identical sources deduped


def test_delete_session_returns_200(client):
    _sessions["to-del"] = {"memory": MagicMock(), "last_access": 0}
    resp = client.delete("/session/to-del")
    assert resp.status_code == 200
    assert resp.json() == {"status": "deleted"}


def test_delete_nonexistent_session_returns_404(client):
    resp = client.delete("/session/ghost-session")
    assert resp.status_code == 404
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_api.py -v
```
Expected: `ImportError: cannot import name 'app' from 'api.main'`

- [ ] **Step 3: Implement api/main.py**

```python
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from langchain.callbacks.streaming_aiter import AsyncIteratorCallbackHandler
from langchain_openai import ChatOpenAI
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from agent.chain import build_chain
from agent.memory import delete_session
from retrieval.retriever import get_retriever
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="RAG Developer Assistant", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: str
    query: str
    stream: bool = False


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    latency_ms: int


@app.middleware("http")
async def log_latency(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    ms = (time.time() - start) * 1000
    logger.info("%s %s → %d (%.0fms)", request.method, request.url.path, response.status_code, ms)
    return response


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    start = time.time()
    retriever = get_retriever()

    if req.stream:
        handler = AsyncIteratorCallbackHandler()
        llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0, streaming=True, callbacks=[handler])
        chain = build_chain(retriever, req.session_id, llm=llm)

        async def generate():
            task = asyncio.create_task(chain.ainvoke({"question": req.query}))
            async for token in handler.aiter():
                yield token
            await task

        return StreamingResponse(generate(), media_type="text/plain")

    chain = build_chain(retriever, req.session_id)
    result = chain.invoke({"question": req.query})
    sources = list({
        doc.metadata.get("source", "unknown")
        for doc in result.get("source_documents", [])
    })
    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        latency_ms=int((time.time() - start) * 1000),
    )


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    if not delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted"}


@app.get("/health")
async def health():
    return {"status": "ok"}
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_api.py -v
```
Expected: 5 tests PASSED

- [ ] **Step 5: Smoke-test the server**

```bash
uvicorn api.main:app --reload &
sleep 2
curl -s http://localhost:8000/health
# Expected: {"status":"ok"}
kill %1
```

- [ ] **Step 6: Commit**

```bash
git add api/main.py tests/test_api.py
git commit -m "feat: add FastAPI service with /chat, /session, /health endpoints and streaming"
```

---

## Task 10: Evaluation Harness

**Files:**
- Create: `eval/test_suite.json`
- Create: `eval/evaluate.py`
- Create: `tests/test_evaluate.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_evaluate.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_evaluate.py -v
```
Expected: `ImportError: cannot import name 'load_test_suite' from 'eval.evaluate'`

- [ ] **Step 3: Create eval/test_suite.json**

```json
[
  {
    "question": "What is the maximum number of threads per CUDA block?",
    "answer": "1024"
  },
  {
    "question": "What is a CUDA warp?",
    "answer": "A warp is a group of 32 threads that execute in lockstep on a single SM."
  },
  {
    "question": "What is the difference between shared memory and global memory in CUDA?",
    "answer": "Shared memory is on-chip and shared within a thread block; global memory is off-chip and accessible by all threads."
  },
  {
    "question": "How do you synchronize threads within a CUDA block?",
    "answer": "__syncthreads()"
  },
  {
    "question": "What is CUDA Unified Memory?",
    "answer": "Unified Memory creates a pool of managed memory accessible by both CPU and GPU with automatic migration."
  }
]
```

- [ ] **Step 4: Create eval/evaluate.py**

```python
import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from retrieval.retriever import get_retriever
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("eval/results")
TEST_SUITE_PATH = Path("eval/test_suite.json")


def load_test_suite() -> list[dict]:
    with open(TEST_SUITE_PATH) as f:
        return json.load(f)


def compute_precision_at_5(docs: list[Document], ground_truth: str) -> float:
    if not docs:
        return 0.0
    hits = sum(1 for doc in docs if ground_truth.lower() in doc.page_content.lower())
    return hits / len(docs)


def llm_judge(query: str, answer: str, context: str, aspect: str) -> float:
    llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0)
    if aspect == "faithfulness":
        prompt = (
            f"Rate 0–1 how faithful this answer is to the context.\n"
            f"1.0 = fully grounded, 0.0 = hallucinated.\n"
            f"Context: {context[:2000]}\nAnswer: {answer}\nReturn only a number."
        )
    else:
        prompt = (
            f"Rate 0–1 how relevant this answer is to the question.\n"
            f"1.0 = perfectly on-topic, 0.0 = off-topic.\n"
            f"Question: {query}\nAnswer: {answer}\nReturn only a number."
        )
    resp = llm.invoke(prompt)
    try:
        return max(0.0, min(1.0, float(resp.content.strip())))
    except ValueError:
        logger.warning("LLM judge returned non-numeric: %r", resp.content)
        return 0.0


def run_evaluation(retriever_type: str, chunk_size: int) -> dict:
    retriever = get_retriever(retriever_type=retriever_type, k=5)
    test_cases = load_test_suite()
    llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0)
    rows = []

    for i, case in enumerate(test_cases, 1):
        query = case["question"]
        ground_truth = case["answer"]
        logger.info("[%d/%d] Evaluating: %s", i, len(test_cases), query[:60])

        docs = retriever.invoke(query)
        precision = compute_precision_at_5(docs, ground_truth)
        context = "\n\n".join(doc.page_content for doc in docs)
        answer = llm.invoke(f"Context: {context}\n\nQuestion: {query}\n\nAnswer:").content
        faithfulness = llm_judge(query, answer, context, "faithfulness")
        relevance = llm_judge(query, answer, context, "relevance")

        rows.append({
            "question": query,
            "precision_at_5": precision,
            "faithfulness": faithfulness,
            "relevance": relevance,
        })

    return {
        "precision_at_5": sum(r["precision_at_5"] for r in rows) / len(rows),
        "faithfulness": sum(r["faithfulness"] for r in rows) / len(rows),
        "relevance": sum(r["relevance"] for r in rows) / len(rows),
        "details": rows,
    }


def save_results(metrics: dict, retriever_type: str, chunk_size: int) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"eval_{ts}_{retriever_type}_cs{chunk_size}.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "precision_at_5", "faithfulness", "relevance"])
        writer.writeheader()
        writer.writerows(metrics["details"])

    print(f"\n=== Evaluation Results ===")
    print(f"Precision@5:  {metrics['precision_at_5']:.3f}  (target ≥ 0.87)")
    print(f"Faithfulness: {metrics['faithfulness']:.3f}  (target ≥ 0.80)")
    print(f"Relevance:    {metrics['relevance']:.3f}")
    print(f"Saved to:     {csv_path}")
    return csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument("--retriever", default="chroma", choices=["chroma", "pinecone"])
    parser.add_argument("--chunk-size", type=int, default=512)
    args = parser.parse_args()
    metrics = run_evaluation(args.retriever, args.chunk_size)
    save_results(metrics, args.retriever, args.chunk_size)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
pytest tests/test_evaluate.py -v
```
Expected: 5 tests PASSED

- [ ] **Step 6: Commit**

```bash
git add eval/test_suite.json eval/evaluate.py tests/test_evaluate.py
git commit -m "feat: add evaluation harness with precision@5, faithfulness, relevance scoring"
```

---

## Task 11: README and Ablation Table

**Files:**
- Create: `README.md`

- [ ] **Step 1: Create README.md**

```markdown
# RAG Developer Assistant

Answers developer questions over NVIDIA CUDA documentation using a RAG pipeline built with LangChain, ChromaDB, and Pinecone.

## Quick Start

```bash
cp .env.example .env          # fill in OPENAI_API_KEY and PINECONE_API_KEY
pip install -r requirements.txt

# 1. Drop CUDA PDF/markdown files into data/docs/
# 2. Ingest
python ingestion/embedder.py

# 3. Run the API
uvicorn api.main:app --reload

# 4. Query
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"s1","query":"What is a CUDA warp?","stream":false}'
```

## Chunking Ablation Results

| chunk_size | chunk_overlap | Embedding    | Precision@5 |
|------------|---------------|--------------|-------------|
| 512        | 50            | OpenAI       | ?           |
| 512        | 100           | OpenAI       | ?           |
| 1024       | 50            | OpenAI       | ?           |
| 1024       | 100           | OpenAI       | ?           |
| 512        | 50            | HuggingFace  | ?           |

Run ablations: `python eval/evaluate.py --retriever chroma --chunk-size 512`

## Architecture

```
data/docs/ → loader.py → chunker.py → embedder.py → ChromaDB / Pinecone
                                                          ↓
                                                    retriever.py
                                                          ↓
  /chat ← api/main.py ← chain.py (ConversationalRetrievalChain) ← memory.py
```

## Tests

```bash
pytest -v
```

## Evaluation

```bash
python eval/evaluate.py --retriever chroma --chunk-size 512
```
Results saved to `eval/results/`.
```

- [ ] **Step 2: Run the full test suite to confirm everything passes**

```bash
pytest -v
```
Expected: all tests PASSED, no failures

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add README with quick start, architecture diagram, and ablation table"
```

---

## Self-Review

### Spec Coverage Check

| PRD Requirement | Task |
|---|---|
| PDF + markdown loaders | Task 2 |
| Recursive + semantic chunking | Task 3 |
| OpenAI + HuggingFace embeddings | Task 4 |
| ChromaDB upsert (persist to `./chroma_db/`) | Task 4 |
| Pinecone upsert (index `cuda-docs-index`) | Task 4 |
| Log chunk count, model, latency | Tasks 4, 5 |
| ChromaDB + Pinecone retriever factory | Task 5 |
| Optional cross-encoder reranker | Task 6 |
| `ConversationalRetrievalChain` with system prompt | Task 8 |
| k=5 retrieval | Tasks 5, 8 |
| Source citation in prompt | Task 8 |
| `ConversationBufferMemory` per session_id | Task 7 |
| 30-minute session expiry | Task 7 |
| `POST /chat` with answer, sources, latency_ms | Task 9 |
| `stream: true` → StreamingResponse | Task 9 |
| `DELETE /session/{id}` | Task 9 |
| `GET /health` | Task 9 |
| Latency logging middleware | Task 9 |
| `eval/test_suite.json` (5 sample entries) | Task 10 |
| precision@5 metric | Task 10 |
| LLM-as-judge faithfulness + relevance | Task 10 |
| Timestamped CSV results | Task 10 |
| CLI `--retriever --chunk-size` | Task 10 |
| pytest per module | All tasks |
| All config from `.env` | Task 1 |
| `uvicorn api.main:app --reload` | Task 9 |
| `__main__` blocks in each module | Tasks 2–10 |
| README with ablation table | Task 11 |

**Gaps noted:** The chunking ablation notebook (`notebooks/chunking_experiments.ipynb`) is in the PRD but not in this plan — it requires actual CUDA docs data to be meaningful and is exploratory, so it should be created manually after ingestion. The `test_suite.json` ships with 5 sample entries; expand to 150 once CUDA docs are ingested.

### No Placeholder Check

Reviewed — no "TBD", "TODO", or "similar to Task N" present. All steps contain complete code or exact commands.

### Type Consistency Check

- `load_documents` → `list[Document]` used consistently in Tasks 2, 3, 4
- `chunk_recursive(docs, chunk_size, chunk_overlap)` → `list[Document]` in Tasks 3, 4
- `get_embeddings(model: str)` → embedding object used in Tasks 4, 5
- `upsert_to_chroma(chunks, embedding_model)` → `Chroma` in Task 4
- `get_retriever(retriever_type, k)` → `VectorStoreRetriever` in Tasks 5, 8, 9
- `rerank(query, docs, top_k)` → `list[Document]` in Task 6
- `get_memory(session_id)` → `ConversationBufferMemory` in Tasks 7, 8
- `build_chain(retriever, session_id, llm=None)` → `ConversationalRetrievalChain` in Tasks 8, 9
- `compute_precision_at_5(docs, ground_truth)` → `float` in Task 10
- `llm_judge(query, answer, context, aspect)` → `float` in Task 10
- `CHROMA_PERSIST_DIR`, `PINECONE_INDEX_NAME` constants defined in Task 4 and imported in Task 5 ✓
