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
