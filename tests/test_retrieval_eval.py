"""Synthetic unit tests for retrieval metrics and scripts/eval_retrieval.py."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import PipelineConfig
from app.retrieval.vector import RetrievedChunk
from evals.metrics import (
    compute_retrieval_metrics,
    first_hit_rank,
    is_retrieval_hit,
    span_covered_by_chunk,
)
from scripts.eval_retrieval import main as eval_main
from scripts.eval_retrieval import run_retrieval_eval


def test_span_coverage_and_group_and_or_hit_rules() -> None:
    span_a = {"doc_id": "d1", "char_start": 100, "char_end": 200, "group": 0}
    span_b = {"doc_id": "d2", "char_start": 10, "char_end": 60, "group": 0}
    span_alt = {"doc_id": "d3", "char_start": 0, "char_end": 50, "group": 1}

    # Exact containment & 80% overlap threshold
    assert span_covered_by_chunk(span_a, {"doc_id": "d1", "char_start": 90, "char_end": 210}, overlap_threshold=0.8)
    assert span_covered_by_chunk(span_a, {"doc_id": "d1", "char_start": 120, "char_end": 220}, overlap_threshold=0.8)
    assert not span_covered_by_chunk(span_a, {"doc_id": "d1", "char_start": 121, "char_end": 220}, overlap_threshold=0.8)

    # Group 0 requires BOTH span_a AND span_b
    chunk_a = {"doc_id": "d1", "char_start": 95, "char_end": 205}
    chunk_b = {"doc_id": "d2", "char_start": 0, "char_end": 70}
    chunk_alt = {"doc_id": "d3", "char_start": 0, "char_end": 60}

    assert not is_retrieval_hit([span_a, span_b], [chunk_a])
    assert is_retrieval_hit([span_a, span_b], [chunk_a, chunk_b])
    assert first_hit_rank([span_a, span_b], [chunk_a, chunk_b]) == 2

    # Different groups are OR alternatives: covering group 1 alone is a hit at rank 1
    assert is_retrieval_hit([span_a, span_b, span_alt], [chunk_alt])
    assert first_hit_rank([span_a, span_b, span_alt], [chunk_alt]) == 1


def test_compute_retrieval_metrics_hand_computed_values() -> None:
    results = [
        {
            "answerable": True,
            "gold_spans": [{"doc_id": "d1", "char_start": 0, "char_end": 20, "group": 0}],
            "retrieved": [{"doc_id": "d1", "char_start": 0, "char_end": 25}],
        },
        {
            "answerable": True,
            "gold_spans": [{"doc_id": "d2", "char_start": 0, "char_end": 20, "group": 0}],
            "retrieved": [
                {"doc_id": "d9", "char_start": 0, "char_end": 25},
                {"doc_id": "d2", "char_start": 0, "char_end": 25},
            ],
        },
        {
            "answerable": True,
            "gold_spans": [{"doc_id": "d3", "char_start": 0, "char_end": 20, "group": 0}],
            "retrieved": [{"doc_id": "d9", "char_start": 0, "char_end": 25}],
        },
        {
            "answerable": False,
            "gold_spans": [],
            "retrieved": [{"doc_id": "d9", "char_start": 0, "char_end": 25}],
        },
    ]
    metrics = compute_retrieval_metrics(results, ks=(1, 3, 5))
    assert metrics["answerable_count"] == 3
    assert metrics["unanswerable_count"] == 1
    assert metrics["recall"]["recall@1"] == {"hits": 1, "total": 3, "rate": 0.3333}
    assert metrics["recall"]["recall@3"] == {"hits": 2, "total": 3, "rate": 0.6667}
    assert metrics["recall"]["recall@5"] == {"hits": 2, "total": 3, "rate": 0.6667}
    # MRR = (1/1 + 1/2 + 0) / 3 = 0.5
    assert metrics["mrr"] == 0.5


def test_eval_retrieval_handles_empty_dataset_and_test_split_guard(tmp_path: Path) -> None:
    empty_ds = tmp_path / "questions.jsonl"
    empty_ds.write_text("", encoding="utf-8")
    results_dir = tmp_path / "results"

    # test split without --allow-test must fail
    rc_blocked = eval_main([
        "--dataset",
        str(empty_ds),
        "--results-dir",
        str(results_dir),
        "--split",
        "test",
    ])
    assert rc_blocked == 1

    # dev split on empty dataset succeeds gracefully and writes JSON summary
    rc_ok = eval_main([
        "--dataset",
        str(empty_ds),
        "--results-dir",
        str(results_dir),
        "--split",
        "dev",
    ])
    assert rc_ok == 0
    saved = list(results_dir.glob("*.json"))
    assert len(saved) == 1
    payload = json.loads(saved[0].read_text(encoding="utf-8"))
    assert payload["metrics"]["answerable_count"] == 0
    assert payload["metrics"]["unanswerable_count"] == 0


def test_run_retrieval_eval_writes_expected_artifact_on_synthetic_data(tmp_path: Path) -> None:
    ds_path = tmp_path / "questions.jsonl"
    results_dir = tmp_path / "results"
    rows = [
        {
            "id": "q-1",
            "question": "Synthetic question?",
            "answerable": True,
            "split": "dev",
            "category": "single_fact",
            "reference_answer": "Synthetic answer.",
            "normalizer_version": "1.0.1",
            "gold_spans": [{"doc_id": "d1", "char_start": 0, "char_end": 20, "text_hash": "a" * 64, "group": 0}],
            "notes": "",
        },
        {
            "id": "q-2",
            "question": "Unanswerable synthetic?",
            "answerable": False,
            "split": "dev",
            "category": "unanswerable_out_of_scope",
            "reference_answer": "",
            "normalizer_version": "1.0.1",
            "gold_spans": [],
            "notes": "",
        },
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cfg = PipelineConfig(chunker="heading", chunk_size=256, chunk_overlap=32, top_k=3)

    def fake_retriever(_q: str, _vec: object, _cfg: PipelineConfig) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(chunk_id=1, doc_id="d1", ordinal=0, char_start=0, char_end=30, text="...", score=0.95)
        ]

    out_path, payload = run_retrieval_eval(
        dataset_path=ds_path,
        results_dir=results_dir,
        config=cfg,
        split="dev",
        retriever_fn=fake_retriever,
    )
    assert out_path.exists()
    assert payload["config_hash"] == cfg.config_hash()
    assert payload["chunker"] == "heading"
    assert payload["embedding_model"] == cfg.embedding_model
    assert payload["top_k"] == 3
    assert payload["metrics"]["answerable_count"] == 1
    assert payload["metrics"]["unanswerable_count"] == 1
    assert payload["metrics"]["recall"]["recall@1"]["rate"] == 1.0
    assert payload["metrics"]["mrr"] == 1.0
