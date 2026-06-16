# RAG Developer Assistant

Answers developer questions over NVIDIA CUDA documentation using a RAG pipeline
built with LangChain (1.x / LCEL), ChromaDB, and Pinecone, served via FastAPI.

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # fill in OPENAI_API_KEY (and PINECONE_API_KEY if using Pinecone)

# 1. Drop CUDA PDF/markdown files into data/docs/
# 2. Ingest into ChromaDB
python ingestion/embedder.py

# 3. Run the API
uvicorn api.main:app --reload

# 4. Query
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"s1","query":"What is a CUDA warp?","stream":false}'
```

Set `"stream": true` to receive the answer as a streamed `text/plain` token
stream instead of a JSON body.

## API

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/chat` | `{session_id, query, stream}` → `{answer, sources, latency_ms}` (or a token stream when `stream:true`) |
| `DELETE` | `/session/{id}` | Clear a session's conversation memory |
| `GET` | `/health` | Liveness check |

## Architecture

```
data/docs/ → loader.py → chunker.py → embedder.py → ChromaDB / Pinecone
                                                          ↓
                                                    retriever.py
                                                          ↓
  /chat ← api/main.py ← chain.py (LCEL retrieval chain ← memory.py)
```

`chain.py` composes a history-aware retriever + a stuff-documents QA chain
(`create_history_aware_retriever` → `create_retrieval_chain`) wrapped in
`RunnableWithMessageHistory`, bound to a per-session `InMemoryChatMessageHistory`
that expires after `SESSION_TTL` seconds.

## Chunking Ablation Results

| chunk_size | chunk_overlap | Embedding    | Precision@5 |
|------------|---------------|--------------|-------------|
| 512        | 50            | OpenAI       | ?           |
| 512        | 100           | OpenAI       | ?           |
| 1024       | 50            | OpenAI       | ?           |
| 1024       | 100           | OpenAI       | ?           |
| 512        | 50            | HuggingFace  | ?           |

Run ablations once real CUDA docs are ingested:
`python eval/evaluate.py --retriever chroma --chunk-size 512`

## Tests

```bash
pytest -v
```

## Evaluation

```bash
python eval/evaluate.py --retriever chroma --chunk-size 512
```

Results (precision@5, faithfulness, relevance) are saved to `eval/results/` as a
timestamped CSV.

## Notes

- **LangChain 1.x.** The legacy `ConversationalRetrievalChain` / `ConversationBufferMemory`
  were removed; this project uses the modern LCEL equivalents.
- **Markdown loading** uses `TextLoader` (header-aware splitting happens in the
  chunker), avoiding the heavy `unstructured` dependency.
- **Intel macOS:** PyTorch is capped at 2.2.2, which requires `numpy<2`; the ML
  stack is pinned accordingly in `requirements.txt`. On Apple Silicon / Linux you
  can relax these pins.
