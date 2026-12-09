"""Generation eval on the dev split using heading 1024/200 dense top-10."""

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

from app.generation.ask import ASK_CONFIG
from evals.generation_metrics import compute_generation_metrics
from scripts.eval_retrieval import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RESULTS_DIR,
    compute_dataset_hash,
    load_normalizer_version,
    load_questions,
)


def _current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _public_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    """Drop chunk text so a committed run file does not store corpus passages."""
    return {key: value for key, value in chunk.items() if key != "text"}


def evaluate_split(
    *,
    dataset_path: Path,
    manifest_path: Path,
    results_dir: Path,
    split: str,
    answer_fn: Any,
) -> tuple[Path, dict[str, Any]]:
    """Run answer_fn over one split and write a generation-eval JSON file."""
    rows = load_questions(dataset_path, split)
    per_question: list[dict[str, Any]] = []
    for row in rows:
        answered = answer_fn(row["question"])
        retrieved = [_public_chunk(chunk) for chunk in answered["retrieved_chunks"]]
        gold_doc_ids = sorted({span["doc_id"] for span in row.get("gold_spans") or []})
        per_question.append(
            {
                "id": row["id"],
                "answerable": row["answerable"],
                "category": row.get("category"),
                "abstained": answered["abstained"],
                "answer": answered["answer"],
                "citations": list(answered["citations"]),
                "retrieved": retrieved,
                "retrieved_doc_ids": sorted({chunk["doc_id"] for chunk in retrieved if "doc_id" in chunk}),
                "gold_doc_ids": gold_doc_ids,
                "model": answered.get("model"),
            }
        )

    metrics = compute_generation_metrics(per_question)
    now = datetime.now(UTC).replace(microsecond=0)
    payload = {
        "timestamp": now.isoformat(),
        "git_commit": _current_git_commit(),
        "split": split,
        "dataset_hash": compute_dataset_hash(dataset_path),
        "normalizer_version": load_normalizer_version(manifest_path),
        "config_hash": ASK_CONFIG.config_hash(),
        "model": ASK_CONFIG.llm_model,
        "temperature": ASK_CONFIG.temperature,
        "config": asdict(ASK_CONFIG),
        "metrics": metrics,
        "results": per_question,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{now.strftime('%Y%m%dT%H%M%SZ')}_{ASK_CONFIG.config_hash()}_generation.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path, payload


def render_generation_summary(metrics: dict[str, Any]) -> str:
    """Markdown table of the deterministic generation metrics."""
    abstention = metrics["unanswerable_abstention"]
    response = metrics["answerable_response"]
    citations = metrics["citation_validity"]
    gold = metrics["gold_doc_citation"]

    def cell(block: dict[str, Any], key: str) -> str:
        rate = block["rate"]
        rate_text = "n/a" if rate is None else f"{rate * 100:.1f}%"
        return f"{block[key]}/{block['total']} ({rate_text})"

    lines = [
        "| Metric | Result |",
        "|---|---|",
        f"| Unanswerable abstention | {cell(abstention['overall'], 'abstained')} |",
        f"| Near-miss abstention | {cell(abstention['unanswerable_near_miss'], 'abstained')} |",
        f"| Out-of-scope abstention | {cell(abstention['unanswerable_out_of_scope'], 'abstained')} |",
        f"| Answerable response rate | {cell(response, 'responded')} |",
        f"| False abstentions | {response['false_abstention_count']} |",
        f"| Citation validity | {cell(citations, 'valid')} |",
        f"| Gold-doc citation hit | {cell(gold, 'hits')} |",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate grounded generation on the heading 1024/200 dense top-10 retriever."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Required explicit flag to evaluate the held-out test split",
    )
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        print(
            "Error: evaluating the held-out 'test' split requires passing --allow-test explicitly.",
            file=sys.stderr,
        )
        return 1

    from app.db.connection import connect_db
    from app.generation.ask import answer_question
    from app.generation.llm import GeminiClient
    from app.ingestion.embedder import SentenceTransformerEmbedder
    from app.retrieval import retrieve

    embedder = SentenceTransformerEmbedder(model_id=ASK_CONFIG.embedding_model)
    llm = GeminiClient(model=ASK_CONFIG.llm_model)

    def answer_fn(question: str) -> dict[str, Any]:
        return answer_question(
            question,
            embedder=embedder.embed_query,
            retriever=lambda query, vec, config: retrieve(conn, query, vec, config),
            llm=llm,
            config=ASK_CONFIG,
        ).as_dict()

    with connect_db() as conn:
        out_path, payload = evaluate_split(
            dataset_path=args.dataset,
            manifest_path=args.manifest,
            results_dir=args.results_dir,
            split=args.split,
            answer_fn=answer_fn,
        )
    print(f"Saved generation eval to {out_path}")
    print(f"model={payload['model']} temperature={payload['temperature']} config_hash={payload['config_hash']}")
    print(render_generation_summary(payload["metrics"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
