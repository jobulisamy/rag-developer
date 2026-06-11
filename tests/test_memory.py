import pytest
import time
from langchain_core.chat_history import InMemoryChatMessageHistory
from agent.memory import get_memory, delete_session, _sessions


def setup_function():
    _sessions.clear()


def test_get_memory_creates_new_session_on_first_call():
    mem = get_memory("sess-1")
    assert isinstance(mem, InMemoryChatMessageHistory)
    assert "sess-1" in _sessions


def test_get_memory_returns_same_object_for_same_session():
    mem1 = get_memory("sess-2")
    mem2 = get_memory("sess-2")
    assert mem1 is mem2


def test_get_memory_different_sessions_have_different_memories():
    mem_a = get_memory("sess-a")
    mem_b = get_memory("sess-b")
    assert mem_a is not mem_b


def test_delete_session_removes_session_and_returns_true():
    get_memory("sess-del")
    assert delete_session("sess-del") is True
    assert "sess-del" not in _sessions


def test_delete_nonexistent_session_returns_false():
    assert delete_session("does-not-exist") is False


def test_expired_sessions_are_purged_on_next_access():
    get_memory("sess-expire")
    _sessions["sess-expire"]["last_access"] = time.time() - 1801
    get_memory("sess-trigger-purge")
    assert "sess-expire" not in _sessions
    assert "sess-trigger-purge" in _sessions


def test_get_memory_updates_last_access_time():
    get_memory("sess-ts")
    old_ts = _sessions["sess-ts"]["last_access"]
    time.sleep(0.01)
    get_memory("sess-ts")
    assert _sessions["sess-ts"]["last_access"] > old_ts


def test_history_records_messages():
    mem = get_memory("sess-msgs")
    mem.add_user_message("What is a warp?")
    mem.add_ai_message("32 threads in lockstep.")
    assert len(mem.messages) == 2
