import logging
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from agent.chain import build_chain
from agent.memory import delete_session
from retrieval.retriever import get_retriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="RAG Developer Assistant", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: str
    query: str
    stream: bool = False


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    latency_ms: int


@app.middleware("http")
async def log_latency(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    ms = (time.time() - start) * 1000
    logger.info("%s %s -> %d (%.0fms)", request.method, request.url.path, response.status_code, ms)
    return response


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    start = time.time()
    retriever = get_retriever()
    chain = build_chain(retriever, req.session_id)

    if req.stream:
        async def generate():
            async for chunk in chain.astream({"input": req.query}):
                token = chunk.get("answer")
                if token:
                    yield token

        return StreamingResponse(generate(), media_type="text/plain")

    result = chain.invoke({"input": req.query})
    sources = list({
        doc.metadata.get("source", "unknown")
        for doc in result.get("context", [])
    })
    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        latency_ms=int((time.time() - start) * 1000),
    )


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    if not delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted"}


@app.get("/health")
async def health():
    return {"status": "ok"}
