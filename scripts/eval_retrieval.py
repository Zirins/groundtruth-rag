"""Retrieval-only evaluation script over evals/dataset/questions.jsonl."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import DEFAULT_EMBEDDING_MODEL, PipelineConfig
from app.db.connection import connect_db
from app.ingestion.embedder import Embedder, SentenceTransformerEmbedder
from app.retrieval.vector import retrieve_vector
from evals.metrics import compute_retrieval_metrics, first_hit_rank

DEFAULT_DATASET_PATH = ROOT_DIR / "evals" / "dataset" / "questions.jsonl"
DEFAULT_RESULTS_DIR = ROOT_DIR / "evals" / "results"


def _current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def load_questions(dataset_path: Path, split: str) -> list[dict[str, Any]]:
    """Load rows for the requested split; returns [] if file is empty."""
    if not dataset_path.exists():
        return []
    raw = dataset_path.read_text(encoding="utf-8")
    if not raw.strip():
        return []
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return [r for r in rows if r.get("split") == split]


def run_retrieval_eval(
    *,
    dataset_path: Path,
    results_dir: Path,
    config: PipelineConfig,
    split: str,
    retriever_fn: Any,
    embedder: Embedder | None = None,
    ks: tuple[int, ...] = (1, 3, 5),
) -> tuple[Path, dict[str, Any]]:
    """Run retrieval over questions in split and save a JSON run artifact."""
    rows = load_questions(dataset_path, split)
    per_question: list[dict[str, Any]] = []

    for row in rows:
        query_vec = embedder.embed_query(row["question"]) if embedder is not None else None
        retrieved_objs = retriever_fn(row["question"], query_vec, config)
        retrieved_dicts = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "ordinal": c.ordinal,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "score": round(c.score, 6),
            }
            for c in retrieved_objs
        ]
        hit_rank = (
            first_hit_rank(
                row.get("gold_spans", []),
                retrieved_dicts,
                overlap_threshold=config.span_overlap_threshold,
            )
            if row.get("answerable") is True
            else None
        )
        per_question.append({
            "id": row["id"],
            "answerable": row["answerable"],
            "category": row.get("category"),
            "gold_spans": row.get("gold_spans", []),
            "retrieved": retrieved_dicts,
            "first_hit_rank": hit_rank,
        })

    effective_ks = tuple(sorted({k for k in ks if k <= config.top_k} | {config.top_k}))
    metrics = compute_retrieval_metrics(
        per_question,
        ks=effective_ks,
        overlap_threshold=config.span_overlap_threshold,
    )

    now = datetime.now(UTC).replace(microsecond=0)
    ts_slug = now.strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "timestamp": now.isoformat(),
        "git_commit": _current_git_commit(),
        "split": split,
        "config_hash": config.config_hash(),
        "index_config_id": config.index_config_id(),
        "chunker": config.chunker,
        "embedding_model": config.embedding_model,
        "top_k": config.top_k,
        "config": asdict(config),
        "metrics": metrics,
        "results": [
            {
                "id": item["id"],
                "answerable": item["answerable"],
                "category": item["category"],
                "first_hit_rank": item["first_hit_rank"],
                "retrieved": item["retrieved"],
            }
            for item in per_question
        ],
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{ts_slug}_{config.config_hash()}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run retrieval-only evaluation against pgvector.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Required explicit flag to evaluate the held-out test split",
    )
    parser.add_argument("--chunker", choices=("fixed", "heading"), default="fixed")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--overlap-threshold", type=float, default=0.8)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        print(
            "Error: evaluating the held-out 'test' split requires passing --allow-test explicitly.",
            file=sys.stderr,
        )
        return 1

    config = PipelineConfig(
        chunker=args.chunker,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        embedding_model=args.embedding_model,
        span_overlap_threshold=args.overlap_threshold,
    )

    rows = load_questions(args.dataset, args.split)
    if not rows:
        out_path, payload = run_retrieval_eval(
            dataset_path=args.dataset,
            results_dir=args.results_dir,
            config=config,
            split=args.split,
            retriever_fn=lambda _q, _v, _c: [],
        )
        print(f"No questions found for split={args.split!r}; wrote empty eval summary to {out_path}")
        return 0

    embedder = SentenceTransformerEmbedder(model_id=config.embedding_model)
    with connect_db() as conn:
        out_path, payload = run_retrieval_eval(
            dataset_path=args.dataset,
            results_dir=args.results_dir,
            config=config,
            split=args.split,
            embedder=embedder,
            retriever_fn=lambda _q, vec, cfg: retrieve_vector(conn, vec, cfg),
        )
    print(f"Saved retrieval eval to {out_path}")
    print(json.dumps(payload["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
