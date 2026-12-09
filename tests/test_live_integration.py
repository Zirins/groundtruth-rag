"""Live PostgreSQL/pgvector + local embedding integration smoke tests (skipped in CI)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.config import PipelineConfig
from app.db.connection import connect_db
from app.ingestion.embedder import SentenceTransformerEmbedder
from app.retrieval import retrieve

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "data" / "manifest.json"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def _extract_query_sentence(chunk_text: str) -> str | None:
    """Pick a clean representative sentence from a chunk for self-retrieval smoke testing."""
    cleaned = " ".join(chunk_text.split())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 35]
    if sentences:
        return sentences[0][:220]
    if len(cleaned) >= 35:
        return cleaned[:220]
    return None


@pytest.mark.live
def test_live_db_offsets_and_manifest_hashes_match_processed_files() -> None:
    """Verify every chunk's [char_start:char_end] and every document's sha256_normalized."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_hashes = {d["doc_id"]: d["sha256_normalized"] for d in manifest["documents"]}
    doc_texts = {
        doc_id: (PROCESSED_DIR / f"{doc_id}.txt").read_text(encoding="utf-8")
        for doc_id in expected_hashes
    }

    with connect_db() as conn, conn.cursor() as cur:
        cur.execute("SELECT doc_id, sha256_normalized FROM documents")
        db_docs = dict(cur.fetchall())
        assert db_docs == expected_hashes

        cur.execute("SELECT doc_id, char_start, char_end, text FROM chunks")
        rows = cur.fetchall()
        assert len(rows) > 0
        for doc_id, char_start, char_end, text in rows:
            assert doc_texts[doc_id][char_start:char_end] == text


@pytest.mark.live
@pytest.mark.parametrize("chunker", ["fixed", "heading"])
@pytest.mark.parametrize("mode", ["dense", "fulltext", "hybrid"])
def test_live_self_retrieval_smoke(chunker: str, mode: str) -> None:
    """Self-retrieval smoke test: a sentence from a chunk should retrieve that chunk (or overlap)."""
    cfg = PipelineConfig(
        chunker=chunker,
        chunk_size=512,
        chunk_overlap=64,
        top_k=10,
        retrieval_mode=mode,
    )
    idx_id = cfg.index_config_id()
    embedder = SentenceTransformerEmbedder(model_id=cfg.embedding_model) if mode != "fulltext" else None

    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, doc_id, char_start, char_end, text
                FROM chunks
                WHERE index_config_id = %s
                ORDER BY id ASC
                """,
                (idx_id,),
            )
            all_rows = cur.fetchall()
        assert len(all_rows) > 0

        # Deterministically sample ~30 chunks evenly across the corpus
        step = max(1, len(all_rows) // 30)
        sample = [r for r in all_rows[::step] if _extract_query_sentence(r[4]) is not None][:30]
        assert len(sample) >= 10

        hits = {1: 0, 5: 0, 10: 0}
        for _cid, doc_id, c_start, c_end, text in sample:
            query = _extract_query_sentence(text)
            assert query is not None
            q_vec = embedder.embed_query(query) if embedder is not None else None
            retrieved = retrieve(conn, query, q_vec, cfg)
            for k in (1, 5, 10):
                matched = any(
                    r.doc_id == doc_id and min(c_end, r.char_end) > max(c_start, r.char_start)
                    for r in retrieved[:k]
                )
                if matched:
                    hits[k] += 1

        print(
            f"\n[smoke:{chunker}:{mode}] n={len(sample)} "
            f"hit@1={hits[1]}/{len(sample)} ({hits[1]/len(sample):.1%}) "
            f"hit@5={hits[5]}/{len(sample)} ({hits[5]/len(sample):.1%}) "
            f"hit@10={hits[10]}/{len(sample)} ({hits[10]/len(sample):.1%})"
        )
        # Sanity bar: self-retrieval should easily exceed 80% at k=5 and 90% at k=10
        assert hits[5] / len(sample) >= 0.8
        assert hits[10] / len(sample) >= 0.9
