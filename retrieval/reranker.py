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
    logger.info("Reranked %d docs -> kept top %d", len(docs), len(result))
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample_docs = [
        Document(page_content="CUDA threads are grouped into blocks.", metadata={}),
        Document(page_content="NumPy is a Python array library.", metadata={}),
        Document(page_content="A warp is 32 threads that execute in lockstep.", metadata={}),
    ]
    reranked = rerank("How are CUDA threads grouped?", sample_docs, top_k=2)
    for doc in reranked:
        print(doc.page_content)
