"""PostgreSQL full-text retrieval using tsvector + ts_rank_cd (not BM25)."""

from __future__ import annotations

from typing import Any

from app.config import PipelineConfig
from app.retrieval.vector import RetrievedChunk


def retrieve_fulltext(
    conn: Any,
    query_text: str,
    config: PipelineConfig,
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks via Postgres websearch_to_tsquery + ts_rank_cd.

    Primary query uses `websearch_to_tsquery('english', query)` (AND semantics for
    high precision). If that returns fewer than `top_k` matches (common for longer
    natural-language questions where one non-stopword is phrased differently), we
    supplement with an OR-relaxed query derived from `plainto_tsquery('english', query)`
    ranked by `ts_rank_cd` (cover density).
    """
    cleaned = query_text.strip()
    if not cleaned:
        return []

    idx_id = config.index_config_id()
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH q AS (
                SELECT websearch_to_tsquery('english', %s) AS tsq
            )
            SELECT
                c.id,
                c.doc_id,
                c.ordinal,
                c.char_start,
                c.char_end,
                c.text,
                ts_rank_cd(c.tsv, q.tsq) AS score
            FROM chunks c, q
            WHERE c.index_config_id = %s
              AND q.tsq != ''::tsquery
              AND c.tsv @@ q.tsq
            ORDER BY score DESC, c.id ASC
            LIMIT %s
            """,
            (cleaned, idx_id, config.top_k),
        )
        rows = list(cur.fetchall())

        if len(rows) < config.top_k:
            seen_ids = [int(r[0]) for r in rows]
            remaining = config.top_k - len(rows)
            cur.execute(
                """
                WITH base AS (
                    SELECT plainto_tsquery('english', %s)::text AS raw_tsq
                ),
                q AS (
                    SELECT CASE
                        WHEN raw_tsq = '' THEN ''::tsquery
                        ELSE replace(raw_tsq, ' & ', ' | ')::tsquery
                    END AS tsq
                    FROM base
                )
                SELECT
                    c.id,
                    c.doc_id,
                    c.ordinal,
                    c.char_start,
                    c.char_end,
                    c.text,
                    ts_rank_cd(c.tsv, q.tsq) AS score
                FROM chunks c, q
                WHERE c.index_config_id = %s
                  AND q.tsq != ''::tsquery
                  AND c.tsv @@ q.tsq
                  AND NOT (c.id = ANY(%s))
                ORDER BY score DESC, c.id ASC
                LIMIT %s
                """,
                (cleaned, idx_id, seen_ids, remaining),
            )
            rows.extend(cur.fetchall())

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
