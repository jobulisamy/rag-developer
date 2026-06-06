import os

os.environ.setdefault("OPENAI_API_KEY", "test-key-openai")
os.environ.setdefault("PINECONE_API_KEY", "test-key-pinecone")
os.environ.setdefault("EMBEDDING_MODEL", "openai")
os.environ.setdefault("RETRIEVER_TYPE", "chroma")
os.environ.setdefault("CHUNK_SIZE", "512")
os.environ.setdefault("CHUNK_OVERLAP", "50")
os.environ.setdefault("LLM_MODEL", "gpt-4o-mini")
os.environ.setdefault("SESSION_TTL", "1800")
