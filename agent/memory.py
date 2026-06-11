import time
import logging
from langchain_core.chat_history import InMemoryChatMessageHistory
import config

logger = logging.getLogger(__name__)

# Per-session store: session_id -> {"memory": InMemoryChatMessageHistory, "last_access": float}
_sessions: dict[str, dict] = {}


def _purge_expired(now: float) -> None:
    expired = [
        sid for sid, data in _sessions.items()
        if now - data["last_access"] > config.SESSION_TTL
    ]
    for sid in expired:
        del _sessions[sid]
        logger.info("Session %s expired and purged", sid)


def get_memory(session_id: str) -> InMemoryChatMessageHistory:
    """Return the chat-message history for a session, creating it on first use.

    Doubles as the ``get_session_history`` callable for
    ``RunnableWithMessageHistory``. Expired sessions are purged on access.
    """
    now = time.time()
    _purge_expired(now)

    if session_id not in _sessions:
        _sessions[session_id] = {
            "memory": InMemoryChatMessageHistory(),
            "last_access": now,
        }
        logger.info("Created new session: %s", session_id)
    else:
        _sessions[session_id]["last_access"] = now

    return _sessions[session_id]["memory"]


def delete_session(session_id: str) -> bool:
    if session_id in _sessions:
        del _sessions[session_id]
        logger.info("Deleted session: %s", session_id)
        return True
    return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mem = get_memory("demo-session")
    print(f"Session count: {len(_sessions)}")
    print(f"Memory type: {type(mem).__name__}")
