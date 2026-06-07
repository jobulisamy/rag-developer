import logging
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def load_documents(docs_dir: str = "data/docs") -> list[Document]:
    """Load all PDF and markdown files under ``docs_dir`` into Documents.

    Markdown is loaded as plain text via ``TextLoader`` (header-aware
    splitting happens later in the chunker), avoiding the heavy
    ``unstructured`` dependency tree.
    """
    docs: list[Document] = []
    path = Path(docs_dir)

    for pdf_file in sorted(path.glob("**/*.pdf")):
        loader = PyPDFLoader(str(pdf_file))
        loaded = loader.load()
        docs.extend(loaded)
        logger.info("Loaded %d pages from %s", len(loaded), pdf_file)

    for md_file in sorted(path.glob("**/*.md")):
        loader = TextLoader(str(md_file), encoding="utf-8")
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
