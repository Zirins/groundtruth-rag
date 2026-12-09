"""Load normalized documents, chunks, and embeddings into PostgreSQL (pgvector)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import PipelineConfig
from app.db.connection import init_db
from app.ingestion.chunker import Chunk, chunk_document
from app.ingestion.embedder import Embedder


@dataclass(frozen=True)
class IngestionStats:
    """Summary metrics from a single corpus ingestion run."""

    index_config_id: str
    chunker: str
    embedding_model: str
    document_count: int
    chunk_count: int
    elapsed_sec: float


def load_corpus_chunks(
    manifest_path: Path,
    processed_dir: Path,
    config: PipelineConfig,
) -> tuple[list[dict[str, Any]], list[Chunk]]:
    """Read manifest + normalized files and produce all chunks for config."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs = manifest["documents"]
    all_chunks: list[Chunk] = []
    for doc in docs:
        doc_id = doc["doc_id"]
        text = (processed_dir / f"{doc_id}.txt").read_text(encoding="utf-8")
        all_chunks.extend(chunk_document(doc_id, text, config))
    return docs, all_chunks


def ingest_into_db(
    conn: Any,
    *,
    manifest_path: Path,
    processed_dir: Path,
    config: PipelineConfig,
    embedder: Embedder,
) -> IngestionStats:
    """Idempotently ingest all normalized documents and embedded chunks for config."""
    t0 = time.perf_counter()
    init_db(conn)
    docs, chunks = load_corpus_chunks(manifest_path, processed_dir, config)
    embeddings = embedder.embed_texts([c.text for c in chunks])
    idx_id = config.index_config_id()

    with conn.cursor() as cur:
        for doc in docs:
            cur.execute(
                """
                INSERT INTO documents (
                    doc_id, url, title, source_group, academic_year,
                    sha256_normalized, normalizer_version, word_count, char_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    url = EXCLUDED.url,
                    title = EXCLUDED.title,
                    source_group = EXCLUDED.source_group,
                    academic_year = EXCLUDED.academic_year,
                    sha256_normalized = EXCLUDED.sha256_normalized,
                    normalizer_version = EXCLUDED.normalizer_version,
                    word_count = EXCLUDED.word_count,
                    char_count = EXCLUDED.char_count
                """,
                (
                    doc["doc_id"],
                    doc["url"],
                    doc["title"],
                    doc["source_group"],
                    doc["academic_year"],
                    doc["sha256_normalized"],
                    doc["normalizer_version"],
                    doc["word_count"],
                    doc["char_count"],
                ),
            )

        cur.execute(
            """
            INSERT INTO index_configs (
                id, chunker, chunk_size, chunk_overlap, embedding_model, embedding_dim
            ) VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                chunker = EXCLUDED.chunker,
                chunk_size = EXCLUDED.chunk_size,
                chunk_overlap = EXCLUDED.chunk_overlap,
                embedding_model = EXCLUDED.embedding_model,
                embedding_dim = EXCLUDED.embedding_dim
            """,
            (
                idx_id,
                config.chunker,
                config.chunk_size,
                config.chunk_overlap,
                embedder.model_id,
                embedder.dim,
            ),
        )

        cur.execute("DELETE FROM chunks WHERE index_config_id = %s", (idx_id,))

        chunk_rows = [
            (
                chunk.doc_id,
                idx_id,
                idx_id,
                embedder.model_id,
                chunk.ordinal,
                chunk.char_start,
                chunk.char_end,
                chunk.text,
                emb,
            )
            for chunk, emb in zip(chunks, embeddings, strict=True)
        ]
        cur.executemany(
            """
            INSERT INTO chunks (
                doc_id, index_config_id, chunker_config_id, embedding_model_id,
                ordinal, char_start, char_end, text, embedding
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            chunk_rows,
        )

    conn.commit()
    elapsed = time.perf_counter() - t0
    return IngestionStats(
        index_config_id=idx_id,
        chunker=config.chunker,
        embedding_model=embedder.model_id,
        document_count=len(docs),
        chunk_count=len(chunks),
        elapsed_sec=round(elapsed, 3),
    )
