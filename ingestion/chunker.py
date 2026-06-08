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
        "Recursive split: %d docs -> %d chunks (size=%d, overlap=%d)",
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
    logger.info("Semantic split: %d docs -> %d chunks", len(docs), len(chunks))
    return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from ingestion.loader import load_documents
    raw_docs = load_documents()
    recursive_chunks = chunk_recursive(raw_docs)
    semantic_chunks = chunk_semantic(raw_docs)
    print(f"Recursive chunks: {len(recursive_chunks)}")
    print(f"Semantic chunks:  {len(semantic_chunks)}")
