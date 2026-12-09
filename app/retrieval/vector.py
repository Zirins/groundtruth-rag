"""Dense cosine-distance top-k retrieval over PostgreSQL + pgvector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.config import PipelineConfig


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with exact offsets into the normalized document."""

    chunk_id: int
    doc_id: str
    ordinal: int
    char_start: int
    char_end: int
    text: str
    score: float


def retrieve_vector(
    conn: Any,
    query_embedding: list[float],
    config: PipelineConfig,
) -> list[RetrievedChunk]:
    """Return top-k chunks by cosine similarity (1 - cosine_distance) for config."""
    idx_id = config.index_config_id()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                id,
                doc_id,
                ordinal,
                char_start,
                char_end,
                text,
                1.0 - (embedding <=> %s::vector) AS score
            FROM chunks
            WHERE index_config_id = %s
            ORDER BY embedding <=> %s::vector ASC, id ASC
            LIMIT %s
            """,
            (query_embedding, idx_id, query_embedding, config.top_k),
        )
        rows = cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=int(row[0]),
            doc_id=str(row[1]),
            ordinal=int(row[2]),
            char_start=int(row[3]),
            char_end=int(row[4]),
            text=str(row[5]),
            score=float(row[6]),
        )
        for row in rows
    ]
