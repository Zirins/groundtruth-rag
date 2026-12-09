"""Synthetic unit tests for fulltext/hybrid config, RRF, per-category metrics, grid skipping, and summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Self

import pytest

from app.config import PipelineConfig
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.vector import RetrievedChunk
from evals.metrics import compute_retrieval_metrics
from scripts.run_experiments import build_grid_configs, run_grid
from scripts.run_experiments import main as grid_main
from scripts.summarize_runs import load_real_runs, render_summary_markdown


def _chunk(cid: int, doc_id: str = "d1", start: int = 0, end: int = 30, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id=doc_id,
        ordinal=cid,
        char_start=start,
        char_end=end,
        text="synthetic text",
        score=score,
    )


def test_pipeline_config_modes_and_rrf_params() -> None:
    cfg_dense = PipelineConfig(retrieval_mode="dense")
    cfg_ft = PipelineConfig(retrieval_mode="fulltext")
    cfg_hyb = PipelineConfig(retrieval_mode="hybrid", rrf_k=60, hybrid_candidate_k=20)
    assert len({cfg_dense.config_hash(), cfg_ft.config_hash(), cfg_hyb.config_hash()}) == 3
    # All three share the same index_config_id because chunker + embedding_model didn't change
    assert cfg_dense.index_config_id() == cfg_ft.index_config_id() == cfg_hyb.index_config_id()

    with pytest.raises(ValueError):
        PipelineConfig(retrieval_mode="bm25")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PipelineConfig(rrf_k=0)
    with pytest.raises(ValueError):
        PipelineConfig(hybrid_candidate_k=0)


def test_reciprocal_rank_fusion_hand_computed_scores_and_tie_break() -> None:
    dense = [_chunk(10, score=0.9), _chunk(20, score=0.8), _chunk(30, score=0.7)]
    fulltext = [_chunk(20, score=0.5), _chunk(40, score=0.4), _chunk(10, score=0.3)]

    fused = reciprocal_rank_fusion(dense, fulltext, rrf_k=60, top_k=3)
    assert [c.chunk_id for c in fused] == [20, 10, 40]
    # chunk 20: dense rank 2 + fulltext rank 1 -> 1/62 + 1/61
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    # chunk 10: dense rank 1 + fulltext rank 3 -> 1/61 + 1/63
    assert fused[1].score == pytest.approx(1 / 61 + 1 / 63)
    # chunk 40: fulltext rank 2 -> 1/62 (beats chunk 30 at dense rank 3 -> 1/63)
    assert fused[2].score == pytest.approx(1 / 62)


def test_metrics_per_category_and_top1_scores_with_counts() -> None:
    rows = [
        {
            "answerable": True,
            "category": "single_fact",
            "gold_spans": [{"doc_id": "d1", "char_start": 0, "char_end": 20, "group": 0}],
            "retrieved": [{"doc_id": "d1", "char_start": 0, "char_end": 25, "score": 0.9}],
        },
        {
            "answerable": True,
            "category": "table_lookup",
            "gold_spans": [{"doc_id": "d2", "char_start": 0, "char_end": 20, "group": 0}],
            "retrieved": [{"doc_id": "d9", "char_start": 0, "char_end": 25, "score": 0.5}],
        },
        {
            "answerable": False,
            "category": "unanswerable_out_of_scope",
            "gold_spans": [],
            "retrieved": [{"doc_id": "d9", "char_start": 0, "char_end": 25, "score": 0.2}],
        },
    ]
    m = compute_retrieval_metrics(rows, ks=(1, 3, 5))
    assert m["top1_score"]["answerable"] == {"n": 2, "total": 2, "mean": 0.7}
    assert m["top1_score"]["unanswerable"] == {"n": 1, "total": 1, "mean": 0.2}
    assert m["by_category"]["single_fact"]["n"] == 1
    assert m["by_category"]["single_fact"]["recall"]["recall@1"] == {"hits": 1, "total": 1, "rate": 1.0}
    assert m["by_category"]["table_lookup"]["n"] == 1
    assert m["by_category"]["table_lookup"]["recall"]["recall@1"] == {"hits": 0, "total": 1, "rate": 0.0}
    assert m["by_category"]["unanswerable_out_of_scope"] == {
        "answerable": False,
        "n": 1,
        "top1_score": {"n": 1, "total": 1, "mean": 0.2},
    }


def test_run_grid_executes_18_combos_skips_on_rerun_and_summarizes(tmp_path: Path) -> None:
    ds_path = tmp_path / "questions.jsonl"
    manifest_path = tmp_path / "manifest.json"
    results_dir = tmp_path / "results"
    manifest_path.write_text(json.dumps({"normalizer_version": "1.0.1", "documents": []}), encoding="utf-8")

    # Empty dataset -> summarize prints "no runs yet" and grid writes 0 files
    ds_path.write_text("", encoding="utf-8")
    assert "No real evaluation runs" in render_summary_markdown(load_real_runs(results_dir))
    assert grid_main(["--dataset", str(ds_path), "--manifest", str(manifest_path), "--results-dir", str(results_dir)]) == 0
    assert list(results_dir.glob("*.json")) == []

    # Test split guard
    assert grid_main(["--dataset", str(ds_path), "--split", "test"]) == 1

    # Populate synthetic dev questions
    synthetic_rows = [
        {
            "id": "q-1",
            "question": "What color are widgets?",
            "answerable": True,
            "split": "dev",
            "category": "single_fact",
            "reference_answer": "Blue.",
            "normalizer_version": "1.0.1",
            "gold_spans": [{"doc_id": "d1", "char_start": 0, "char_end": 20, "text_hash": "a" * 64, "group": 0}],
            "notes": "",
        },
        {
            "id": "q-2",
            "question": "How much does a widget weigh?",
            "answerable": False,
            "split": "dev",
            "category": "unanswerable_near_miss",
            "reference_answer": "",
            "normalizer_version": "1.0.1",
            "gold_spans": [],
            "notes": "",
        },
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in synthetic_rows) + "\n", encoding="utf-8")

    configs = build_grid_configs()
    assert len(configs) == 18

    def fake_retriever(_q: str, _vec: object, cfg: PipelineConfig) -> list[RetrievedChunk]:
        return [_chunk(1, doc_id="d1", start=0, end=25, score=0.85)][: cfg.top_k]

    first = run_grid(
        dataset_path=ds_path,
        manifest_path=manifest_path,
        results_dir=results_dir,
        split="dev",
        configs=configs,
        retriever_fn=fake_retriever,
    )
    assert first["executed"] == 18
    assert first["skipped"] == 0
    assert len(list(results_dir.glob("*.json"))) == 18

    # Second run with identical dataset + manifest skips all 18 combos
    second = run_grid(
        dataset_path=ds_path,
        manifest_path=manifest_path,
        results_dir=results_dir,
        split="dev",
        configs=configs,
        retriever_fn=fake_retriever,
    )
    assert second["executed"] == 0
    assert second["skipped"] == 18
    assert len(list(results_dir.glob("*.json"))) == 18

    # Summary renders Markdown tables with n and per-category breakdown
    runs = load_real_runs(results_dir)
    assert len(runs) == 18
    md = render_summary_markdown(runs)
    assert "### Retrieval Runs Summary" in md
    assert "### Per-Category Breakdown" in md
    assert "single_fact" in md
    assert "unanswerable_near_miss" in md
    assert "2 (1/1)" in md
    assert "1/1 (100.0%)" in md


def test_grid_main_can_limit_the_run_to_one_chunker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "q-1",
                "question": "What color are widgets?",
                "answerable": True,
                "split": "dev",
                "category": "single_fact",
                "reference_answer": "Blue.",
                "normalizer_version": "1.0.1",
                "gold_spans": [
                    {"doc_id": "d1", "char_start": 0, "char_end": 20, "text_hash": "a" * 64, "group": 0}
                ],
                "notes": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"normalizer_version": "1.0.1"}), encoding="utf-8")
    results = tmp_path / "results"

    class FakeEmbedder:
        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def embed_query(self, question: str) -> list[float]:
            del question
            return [0.1]

    class FakeConn:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    monkeypatch.setattr("scripts.run_experiments.SentenceTransformerEmbedder", FakeEmbedder)
    monkeypatch.setattr("scripts.run_experiments.connect_db", lambda: FakeConn())
    monkeypatch.setattr(
        "scripts.run_experiments.retrieve",
        lambda conn, question, vec, cfg: [],
    )

    code = grid_main(
        [
            "--dataset",
            str(dataset),
            "--manifest",
            str(manifest),
            "--results-dir",
            str(results),
            "--chunker",
            "heading",
            "--chunk-size",
            "1024",
            "--chunk-overlap",
            "200",
        ]
    )
    assert code == 0
    saved = list(results.glob("*.json"))
    assert len(saved) == 9
    configs = [json.loads(path.read_text(encoding="utf-8"))["config"] for path in saved]
    assert {row["chunker"] for row in configs} == {"heading"}
    assert {row["chunk_size"] for row in configs} == {1024}
    assert {row["chunk_overlap"] for row in configs} == {200}
    assert {row["span_overlap_threshold"] for row in configs} == {0.8}
