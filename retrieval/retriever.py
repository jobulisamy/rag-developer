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
