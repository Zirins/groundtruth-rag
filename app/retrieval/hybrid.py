"""Hybrid retrieval fusing dense + fulltext results via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from app.config import PipelineConfig
from app.retrieval.fulltext import retrieve_fulltext
from app.retrieval.vector import RetrievedChunk, retrieve_vector


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    fulltext_results: list[RetrievedChunk],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse two ranked lists with RRF: score(d) = sum(1 / (rrf_k + rank))."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    scores: dict[int, float] = {}
    chunks_by_id: dict[int, RetrievedChunk] = {}

    for ranked_list in (dense_results, fulltext_results):
        for rank, chunk in enumerate(ranked_list, start=1):
            chunks_by_id.setdefault(chunk.chunk_id, chunk)
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (rrf_k + rank))

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))[:top_k]
    return [replace(chunks_by_id[cid], score=scores[cid]) for cid in ordered_ids]


def retrieve_hybrid(
    conn: Any,
    query_text: str,
    query_embedding: list[float],
    config: PipelineConfig,
) -> list[RetrievedChunk]:
    """Retrieve top-N dense + top-N fulltext candidates and fuse to top-k via RRF."""
    candidate_k = max(config.hybrid_candidate_k, config.top_k)
    cand_config = replace(config, top_k=candidate_k)
    dense_hits = retrieve_vector(conn, query_embedding, cand_config)
    fulltext_hits = retrieve_fulltext(conn, query_text, cand_config)
    return reciprocal_rank_fusion(
        dense_hits,
        fulltext_hits,
        rrf_k=config.rrf_k,
        top_k=config.top_k,
    )
