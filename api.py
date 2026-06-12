# =============================================================================
# api.py
# FastAPI server — memory-enabled RAG pipeline exposed as HTTP/streaming API.
#
# Memory design: STATELESS on the server.
# The client owns chat history and sends it with every request.
# =============================================================================

import os
from typing import AsyncGenerator, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import config

# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------
_vectordb = None
_qa_chain = None


def _needs_ingest() -> bool:
    if config.VECTOR_STORE == "chroma":
        return not (os.path.exists(config.DB_DIR) and os.listdir(config.DB_DIR))

    if config.VECTOR_STORE == "qdrant":
        try:
            from qdrant_client import QdrantClient

            kw = {
                "host": config.QDRANT_HOST,
                "port": config.QDRANT_PORT,
                "https": config.QDRANT_HTTPS,
            }
            if config.QDRANT_API_KEY:
                kw["api_key"] = config.QDRANT_API_KEY

            client = QdrantClient(**kw)
            existing = {c.name for c in client.get_collections().collections}
            return config.QDRANT_COLLECTION not in existing
        except Exception:
            return True

    return True


def _get_chain():
    global _vectordb, _qa_chain

    if _qa_chain is not None:
        return _qa_chain

    from utils import (
        load_documents,
        split_documents,
        build_or_load_vector_db,
        create_llm,
        create_qa_chain,
    )

    if _needs_ingest():
        print("[startup] Ingesting documents ...")
        docs = load_documents(config.DATA_DIR)
        chunks = split_documents(docs)
        _vectordb = build_or_load_vector_db(documents=chunks)
    else:
        print("[startup] Loading existing vector store ...")
        _vectordb = build_or_load_vector_db()

    llm = create_llm()
    _qa_chain = create_qa_chain(llm, _vectordb)

    print("[startup] QA chain ready.")
    return _qa_chain


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RAG API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    chat_history: List[ChatMessage] = []


class ChatResponse(BaseModel):
    question: str
    answer: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_lc_history(history: List[ChatMessage]):
    from langchain_core.messages import HumanMessage, AIMessage

    msgs = []
    for m in history:
        if m.role == "user":
            msgs.append(HumanMessage(content=m.content))
        elif m.role == "assistant":
            msgs.append(AIMessage(content=m.content))
    return msgs


# ---------------------------------------------------------------------------
# Streaming (SSE)
# ---------------------------------------------------------------------------
async def _token_stream(question: str, lc_history) -> AsyncGenerator[str, None]:
    chain = _get_chain()

    answer_buffer = ""

    try:
        async for chunk in chain.astream(
            {"input": question, "chat_history": lc_history}
        ):
            if isinstance(chunk, dict):
                token = chunk.get("answer", "")
                if token:
                    answer_buffer += token
                    yield f"data: {token}\n\n"

        yield "data: [DONE]\n\n"

    except Exception as e:
        yield f"data: [ERROR] {str(e)}\n\n"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Empty question")

    lc_history = _build_lc_history(req.chat_history)

    return StreamingResponse(
        _token_stream(req.question, lc_history),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Empty question")

    lc_history = _build_lc_history(req.chat_history)

    chain = _get_chain()

    try:
        result = await chain.ainvoke(
            {"input": req.question, "chat_history": lc_history}
        )

        answer = result.get("answer", "") if isinstance(result, dict) else str(result)

        return ChatResponse(question=req.question, answer=answer)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/info")
async def info():
    return {
        "vector_store": config.VECTOR_STORE,
        "embedding_model": config.EMBEDDING_MODEL,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "top_k": config.TOP_K,
        "memory": "stateless (client-owned history)",
    }