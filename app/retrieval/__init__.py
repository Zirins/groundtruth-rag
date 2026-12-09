"""Unified retrieval dispatcher across dense, fulltext, and hybrid modes."""

from __future__ import annotations

from typing import Any

from app.config import PipelineConfig
from app.retrieval.fulltext import retrieve_fulltext
from app.retrieval.hybrid import reciprocal_rank_fusion, retrieve_hybrid
from app.retrieval.vector import RetrievedChunk, retrieve_vector

__all__ = [
    "RetrievedChunk",
    "reciprocal_rank_fusion",
    "retrieve",
    "retrieve_fulltext",
    "retrieve_hybrid",
    "retrieve_vector",
]


def retrieve(
    conn: Any,
    query_text: str,
    query_embedding: list[float] | None,
    config: PipelineConfig,
) -> list[RetrievedChunk]:
    """Dispatch retrieval according to config.retrieval_mode."""
    if config.retrieval_mode == "dense":
        if query_embedding is None:
            raise ValueError("query_embedding is required for dense retrieval")
        return retrieve_vector(conn, query_embedding, config)
    if config.retrieval_mode == "fulltext":
        return retrieve_fulltext(conn, query_text, config)
    if config.retrieval_mode == "hybrid":
        if query_embedding is None:
            raise ValueError("query_embedding is required for hybrid retrieval")
        return retrieve_hybrid(conn, query_text, query_embedding, config)
    raise ValueError(f"Unsupported retrieval_mode: {config.retrieval_mode!r}")
