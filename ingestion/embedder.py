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
