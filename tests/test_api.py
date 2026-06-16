import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from agent.memory import _sessions


def setup_function():
    _sessions.clear()


@pytest.fixture()
def client():
    mock_retriever = MagicMock()
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = {
        "answer": "A CUDA warp is 32 threads executing in lockstep.",
        "context": [
            MagicMock(metadata={"source": "cuda_programming_guide.pdf"}),
            MagicMock(metadata={"source": "cuda_programming_guide.pdf"}),
        ],
    }
    with patch("api.main.get_retriever", return_value=mock_retriever), \
         patch("api.main.build_chain", return_value=mock_chain):
        from api.main import app
        yield TestClient(app)


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_returns_answer_sources_latency(client):
    resp = client.post("/chat", json={
        "session_id": "s1",
        "query": "What is a CUDA warp?",
        "stream": False,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "A CUDA warp is 32 threads executing in lockstep."
    assert "cuda_programming_guide.pdf" in body["sources"]
    assert isinstance(body["latency_ms"], int)


def test_chat_deduplicates_sources(client):
    resp = client.post("/chat", json={"session_id": "s2", "query": "blocks?", "stream": False})
    assert resp.status_code == 200
    assert len(resp.json()["sources"]) == 1  # two identical sources deduped


def test_delete_session_returns_200(client):
    _sessions["to-del"] = {"memory": MagicMock(), "last_access": 0}
    resp = client.delete("/session/to-del")
    assert resp.status_code == 200
    assert resp.json() == {"status": "deleted"}


def test_delete_nonexistent_session_returns_404(client):
    resp = client.delete("/session/ghost-session")
    assert resp.status_code == 404
