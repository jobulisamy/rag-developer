import logging
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from agent.memory import get_memory
import config

logger = logging.getLogger(__name__)

# Rewrites a follow-up question into a standalone one using chat history,
# so retrieval works across conversational turns.
_CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, rewrite the "
     "question so it is fully self-contained. Do NOT answer it; only "
     "reformulate it if it references earlier turns, otherwise return it as-is."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

_QA_SYSTEM = """You are a developer assistant for NVIDIA CUDA documentation.
Answer the question using ONLY the retrieved context below.
If the context does not contain enough information, say:
"I don't have enough information in the documentation to answer that."
Cite the source document (filename or URL) for each factual claim.

Context:
{context}"""

_QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _QA_SYSTEM),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def build_chain(
    retriever: Runnable,
    session_id: str,
    llm=None,
) -> Runnable:
    """Build a conversational RAG chain bound to a session's chat history.

    LangChain-1.x LCEL replacement for the removed
    ``ConversationalRetrievalChain``: a history-aware retriever feeds a
    stuff-documents QA chain, wrapped in ``RunnableWithMessageHistory`` and
    pinned to ``session_id``.

    Invoke with ``{"input": <query>}``. The result dict has ``"answer"``
    (str) and ``"context"`` (list[Document] of retrieved sources).
    """
    if llm is None:
        llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0, streaming=True)

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, _CONTEXTUALIZE_PROMPT,
    )
    qa_chain = create_stuff_documents_chain(llm, _QA_PROMPT)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

    conversational = RunnableWithMessageHistory(
        rag_chain,
        get_memory,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )
    logger.info("Built chain for session %s", session_id)
    return conversational.with_config(configurable={"session_id": session_id})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from retrieval.retriever import get_retriever
    retriever = get_retriever()
    chain = build_chain(retriever, "demo-session")
    result = chain.invoke({"input": "What is a CUDA warp?"})
    print(result["answer"])
    for doc in result.get("context", []):
        print(f"  source: {doc.metadata.get('source', '?')}")
