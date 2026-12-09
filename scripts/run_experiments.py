"""Grid runner over chunker x retrieval_mode x top_k with idempotent run skipping."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import (
    DEFAULT_EMBEDDING_MODEL,
    ChunkerType,
    PipelineConfig,
    RetrievalMode,
)
from app.db.connection import connect_db
from app.ingestion.embedder import Embedder, SentenceTransformerEmbedder
from app.retrieval import retrieve
from scripts.eval_retrieval import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RESULTS_DIR,
    compute_dataset_hash,
    load_normalizer_version,
    load_questions,
    run_retrieval_eval,
)

DEFAULT_CHUNKERS: tuple[ChunkerType, ...] = ("fixed", "heading")
DEFAULT_MODES: tuple[RetrievalMode, ...] = ("dense", "fulltext", "hybrid")
DEFAULT_KS: tuple[int, ...] = (3, 5, 10)


def find_existing_run_keys(results_dir: Path) -> set[tuple[str, str, str, str]]:
    """Return {(config_hash, dataset_hash, normalizer_version, split)} already saved."""
    keys: set[tuple[str, str, str, str]] = set()
    if not results_dir.exists():
        return keys
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        cfg_hash = data.get("config_hash")
        ds_hash = data.get("dataset_hash")
        norm_ver = data.get("normalizer_version")
        split = data.get("split")
        if all(isinstance(v, str) and v for v in (cfg_hash, ds_hash, norm_ver, split)):
            keys.add((cfg_hash, ds_hash, norm_ver, split))
    return keys


def build_grid_configs(
    *,
    chunkers: Sequence[ChunkerType] = DEFAULT_CHUNKERS,
    modes: Sequence[RetrievalMode] = DEFAULT_MODES,
    ks: Sequence[int] = DEFAULT_KS,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    rrf_k: int = 60,
    hybrid_candidate_k: int = 20,
    overlap_threshold: float = 0.8,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[PipelineConfig]:
    """Build the ordered experiment grid of PipelineConfig objects."""
    configs: list[PipelineConfig] = []
    for chunker in chunkers:
        for mode in modes:
            for k in ks:
                configs.append(
                    PipelineConfig(
                        chunker=chunker,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        top_k=k,
                        retrieval_mode=mode,
                        rrf_k=rrf_k,
                        hybrid_candidate_k=hybrid_candidate_k,
                        embedding_model=embedding_model,
                        span_overlap_threshold=overlap_threshold,
                    )
                )
    return configs


def run_grid(
    *,
    dataset_path: Path,
    manifest_path: Path,
    results_dir: Path,
    split: str,
    configs: Sequence[PipelineConfig],
    retriever_fn: Any,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Execute grid combos, skipping any already saved for the same config+dataset+normalizer."""
    t0 = time.perf_counter()
    rows = load_questions(dataset_path, split)
    if not rows:
        return {
            "executed": 0,
            "skipped": 0,
            "written_paths": [],
            "empty_dataset": True,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    ds_hash = compute_dataset_hash(dataset_path)
    norm_ver = load_normalizer_version(manifest_path)
    existing = find_existing_run_keys(results_dir)

    executed = 0
    skipped = 0
    written_paths: list[Path] = []

    for cfg in configs:
        key = (cfg.config_hash(), ds_hash, norm_ver, split)
        if key in existing:
            skipped += 1
            continue
        out_path, _ = run_retrieval_eval(
            dataset_path=dataset_path,
            results_dir=results_dir,
            manifest_path=manifest_path,
            config=cfg,
            split=split,
            retriever_fn=retriever_fn,
            embedder=embedder,
        )
        existing.add(key)
        written_paths.append(out_path)
        executed += 1

    return {
        "executed": executed,
        "skipped": skipped,
        "written_paths": written_paths,
        "empty_dataset": False,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run retrieval experiment grid (chunker x mode x k) with idempotent skipping."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Required explicit flag to run experiments on the held-out test split",
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument(
        "--chunker",
        action="append",
        choices=DEFAULT_CHUNKERS,
        dest="chunkers",
        help="Limit the grid to this chunker. Repeat to include more than one. Default: fixed and heading.",
    )
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--hybrid-candidate-k", type=int, default=20)
    parser.add_argument("--overlap-threshold", type=float, default=0.8)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        print(
            "Error: evaluating the held-out 'test' split requires passing --allow-test explicitly.",
            file=sys.stderr,
        )
        return 1

    rows = load_questions(args.dataset, args.split)
    if not rows:
        print(
            f"Dataset {args.dataset} has 0 questions for split={args.split!r}; "
            "skipping grid run (no result files written)."
        )
        return 0

    selected_chunkers: tuple[ChunkerType, ...] = (
        tuple(args.chunkers) if args.chunkers else DEFAULT_CHUNKERS
    )
    configs = build_grid_configs(
        chunkers=selected_chunkers,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        rrf_k=args.rrf_k,
        hybrid_candidate_k=args.hybrid_candidate_k,
        overlap_threshold=args.overlap_threshold,
        embedding_model=args.embedding_model,
    )

    embedder = SentenceTransformerEmbedder(model_id=args.embedding_model)
    with connect_db() as conn:
        summary = run_grid(
            dataset_path=args.dataset,
            manifest_path=args.manifest,
            results_dir=args.results_dir,
            split=args.split,
            configs=configs,
            embedder=embedder,
            retriever_fn=lambda q, vec, cfg: retrieve(conn, q, vec, cfg),
        )

    print(
        f"Grid complete (split={args.split}): executed={summary['executed']}, "
        f"skipped={summary['skipped']}, elapsed={summary['elapsed_sec']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
