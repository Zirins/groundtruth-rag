"""CLI to chunk, embed, and ingest the frozen normalized corpus into PostgreSQL (pgvector)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import DEFAULT_EMBEDDING_MODEL, PipelineConfig
from app.db.connection import connect_db
from app.ingestion.embedder import SentenceTransformerEmbedder
from app.ingestion.loader import ingest_into_db, load_corpus_chunks

DEFAULT_MANIFEST_PATH = ROOT_DIR / "data" / "manifest.json"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest normalized corpus chunks into PostgreSQL/pgvector.")
    parser.add_argument("--chunker", choices=("fixed", "heading"), default="fixed")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Compute chunk counts without DB writes")
    args = parser.parse_args(argv)

    config = PipelineConfig(
        chunker=args.chunker,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.embedding_model,
    )

    if args.dry_run:
        t0 = time.perf_counter()
        docs, chunks = load_corpus_chunks(args.manifest, args.processed_dir, config)
        elapsed = time.perf_counter() - t0
        print(
            f"[dry-run] index_config_id={config.index_config_id()} chunker={config.chunker} "
            f"docs={len(docs)} chunks={len(chunks)} elapsed={elapsed:.3f}s"
        )
        return 0

    embedder = SentenceTransformerEmbedder(model_id=config.embedding_model)
    with connect_db() as conn:
        stats = ingest_into_db(
            conn,
            manifest_path=args.manifest,
            processed_dir=args.processed_dir,
            config=config,
            embedder=embedder,
        )
    print(
        f"Ingested docs={stats.document_count} chunks={stats.chunk_count} "
        f"chunker={stats.chunker} model={stats.embedding_model} "
        f"index_config_id={stats.index_config_id} elapsed={stats.elapsed_sec}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
