"""FastAPI app: GET /health and POST /ask."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from app.generation.ask import AskResult


class AskRequest(BaseModel):
    """JSON body for POST /ask."""

    model_config = ConfigDict(extra="forbid")

    question: str


AnswerFn = Callable[[str], dict[str, Any]]


_runtime: dict[str, Any] = {}


def _default_answer(question: str) -> dict[str, Any]:
    from app.db.connection import connect_db
    from app.generation.ask import ASK_CONFIG, answer_question
    from app.generation.llm import GeminiClient
    from app.ingestion.embedder import SentenceTransformerEmbedder
    from app.retrieval import retrieve

    if "llm" not in _runtime:
        _runtime["embedder"] = SentenceTransformerEmbedder(model_id=ASK_CONFIG.embedding_model)
        _runtime["llm"] = GeminiClient(model=ASK_CONFIG.llm_model)
    embedder = _runtime["embedder"]
    llm = _runtime["llm"]
    with connect_db() as conn:
        result: AskResult = answer_question(
            question,
            embedder=embedder.embed_query,
            retriever=lambda query, vec, config: retrieve(conn, query, vec, config),
            llm=llm,
            config=ASK_CONFIG,
        )
    return result.as_dict()


def create_app(answer_fn: AnswerFn | None = None) -> FastAPI:
    """Build the API. Tests inject answer_fn so import does not open the database or call Gemini."""
    app = FastAPI(title="groundtruth", version="0.1.0")
    answer = answer_fn

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(body: AskRequest) -> dict[str, Any]:
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="question must not be blank")
        started = time.perf_counter()
        fn = answer if answer is not None else _default_answer
        payload = fn(question)
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        return {
            "answer": payload["answer"],
            "abstained": payload["abstained"],
            "citations": list(payload["citations"]),
            "retrieved_chunks": payload["retrieved_chunks"],
            "model": payload["model"],
            "latency_ms": elapsed_ms,
        }

    return app


app = create_app()
