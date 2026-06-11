import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from agent.chain import build_chain
from agent.memory import _sessions


def setup_function():
    _sessions.clear()


def _fake_retriever(docs):
    return RunnableLambda(lambda query: docs)


def _fake_llm(*responses):
    # FakeListChatModel cycles through responses, so it is safe across turns.
    return FakeListChatModel(responses=list(responses))


SOURCES = [
    Document(page_content="A warp is 32 threads executing in lockstep.",
             metadata={"source": "cuda_guide.pdf"}),
]


def test_build_chain_invoke_returns_answer_and_context():
    chain = build_chain(
        _fake_retriever(SOURCES),
        "sess-answer",
        llm=_fake_llm("A warp is 32 threads [cuda_guide.pdf]."),
    )
    result = chain.invoke({"input": "What is a CUDA warp?"})
    assert result["answer"] == "A warp is 32 threads [cuda_guide.pdf]."
    assert result["context"] == SOURCES


def test_build_chain_records_history_in_session():
    chain = build_chain(_fake_retriever(SOURCES), "sess-hist", llm=_fake_llm("ans"))
    chain.invoke({"input": "What is a warp?"})
    messages = _sessions["sess-hist"]["memory"].messages
    assert len(messages) == 2  # human question + ai answer


def test_build_chain_accumulates_history_across_turns():
    chain = build_chain(_fake_retriever(SOURCES), "sess-multi", llm=_fake_llm("a1", "a2"))
    chain.invoke({"input": "first?"})
    chain.invoke({"input": "second?"})
    assert len(_sessions["sess-multi"]["memory"].messages) == 4


def test_build_chain_isolates_sessions():
    retr = _fake_retriever(SOURCES)
    build_chain(retr, "sess-x", llm=_fake_llm("x")).invoke({"input": "q"})
    assert "sess-x" in _sessions
    assert "sess-y" not in _sessions


def test_build_chain_uses_custom_llm_response():
    chain = build_chain(
        _fake_retriever(SOURCES),
        "sess-custom",
        llm=_fake_llm("CUSTOM-ANSWER"),
    )
    result = chain.invoke({"input": "anything"})
    assert result["answer"] == "CUSTOM-ANSWER"
