"""Unit tests for grounded generation, the call cap, and abstention metrics. No live API."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import PipelineConfig
from app.generation.ask import answer_question
from app.generation.llm import (
    DEFAULT_LLM_MODEL,
    GeminiClient,
    LlmCallCapExceeded,
    build_cache_key,
    load_env_file,
)
from app.generation.prompt import build_grounded_prompt
from app.main import create_app
from app.retrieval.vector import RetrievedChunk
from evals.generation_metrics import compute_generation_metrics
from scripts.eval_generation import evaluate_split


def _chunk(doc_id: str, text: str, *, ordinal: int = 0, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=ordinal + 1,
        doc_id=doc_id,
        ordinal=ordinal,
        char_start=0,
        char_end=len(text),
        text=text,
        score=score,
    )


def test_prompt_requires_chunks_only_and_explicit_abstention() -> None:
    prompt = build_grounded_prompt(
        "What color are widgets?",
        [_chunk("doc_widgets", "Widgets are blue.")],
    )
    lowered = prompt.lower()
    assert "only" in lowered
    assert "do not use outside knowledge" in lowered
    assert "abstained" in lowered
    assert "explicitly" in lowered
    assert "doc_widgets" in prompt
    assert "Widgets are blue." in prompt
    assert "What color are widgets?" in prompt


def test_cache_key_depends_on_model_and_prompt() -> None:
    left = build_cache_key(model="gemini-3.8-flash", prompt="same", temperature=0.0)
    right = build_cache_key(model="other-model", prompt="same", temperature=0.0)
    again = build_cache_key(model="gemini-3.8-flash", prompt="same", temperature=0.0)
    assert left == again
    assert left != right


class _FakeModels:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: str, config: dict[str, object]) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(
            text=json.dumps(self.payload),
            parsed=self.payload,
            model_version="gemini-3.8-flash-001",
        )


def test_live_call_is_cached_and_uses_temperature_zero(tmp_path: Path) -> None:
    models = _FakeModels(
        {"abstained": False, "answer": "Widgets are blue.", "citations": ["doc_widgets"]}
    )
    client = GeminiClient(
        model=DEFAULT_LLM_MODEL,
        cache_dir=tmp_path,
        max_calls=50,
        client=SimpleNamespace(models=models),
    )
    first = client.generate("prompt-a")
    second = client.generate("prompt-a")

    assert len(models.calls) == 1
    assert models.calls[0]["model"] == "gemini-3.8-flash"
    config = models.calls[0]["config"]
    assert isinstance(config, dict)
    assert config["temperature"] == 0
    assert config["response_mime_type"] == "application/json"
    assert first.cached is False
    assert second.cached is True
    assert second.answer == "Widgets are blue."
    assert second.citations == ("doc_widgets",)
    assert second.model_version == "gemini-3.8-flash-001"
    assert client.live_calls == 1


def test_transient_503_is_retried_without_spending_the_failed_attempt(tmp_path: Path) -> None:
    models = _FakeModels({"abstained": True, "answer": "Not in the chunks.", "citations": []})
    real_generate = models.generate_content
    state = {"calls": 0}

    def flaky_generate(*, model: str, contents: str, config: dict[str, object]) -> SimpleNamespace:
        state["calls"] += 1
        if state["calls"] == 1:
            raise SimpleNamespaceError(503)
        return real_generate(model=model, contents=contents, config=config)

    models.generate_content = flaky_generate  # type: ignore[method-assign]
    slept: list[float] = []
    client = GeminiClient(
        model=DEFAULT_LLM_MODEL,
        cache_dir=tmp_path,
        max_calls=1,
        client=SimpleNamespace(models=models),
        sleeper=slept.append,
    )
    result = client.generate("prompt-a")
    assert result.abstained is True
    assert client.live_calls == 1
    assert slept == [2.0]


class SimpleNamespaceError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"status {code}")
        self.code = code


def test_call_cap_blocks_a_new_request_but_not_a_cache_hit(tmp_path: Path) -> None:
    models = _FakeModels({"abstained": True, "answer": "Not in the chunks.", "citations": []})
    client = GeminiClient(
        model=DEFAULT_LLM_MODEL,
        cache_dir=tmp_path,
        max_calls=1,
        client=SimpleNamespace(models=models),
    )
    client.generate("first")
    client.generate("first")
    with pytest.raises(LlmCallCapExceeded):
        client.generate("second")
    assert client.live_calls == 1


def test_env_file_sets_missing_key_without_overriding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-file\nMAX_LLM_CALLS=7\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("MAX_LLM_CALLS", "3")
    load_env_file(env_file)
    assert __import__("os").environ["GEMINI_API_KEY"] == "from-file"
    assert __import__("os").environ["MAX_LLM_CALLS"] == "3"


def test_generation_metrics_are_deterministic() -> None:
    rows = [
        {
            "answerable": True,
            "category": "single_fact",
            "abstained": False,
            "citations": ["doc_a", "missing"],
            "retrieved_doc_ids": ["doc_a"],
            "gold_doc_ids": ["doc_a"],
        },
        {
            "answerable": True,
            "category": "multi_passage",
            "abstained": True,
            "citations": [],
            "retrieved_doc_ids": ["doc_b"],
            "gold_doc_ids": ["doc_b"],
        },
        {
            "answerable": False,
            "category": "unanswerable_near_miss",
            "abstained": True,
            "citations": ["doc_b"],
            "retrieved_doc_ids": ["doc_b"],
            "gold_doc_ids": [],
        },
        {
            "answerable": False,
            "category": "unanswerable_out_of_scope",
            "abstained": False,
            "citations": ["not_retrieved"],
            "retrieved_doc_ids": ["doc_c"],
            "gold_doc_ids": [],
        },
    ]
    metrics = compute_generation_metrics(rows)
    assert metrics["unanswerable_abstention"]["overall"] == {"abstained": 1, "total": 2, "rate": 0.5}
    assert metrics["unanswerable_abstention"]["unanswerable_near_miss"]["rate"] == 1.0
    assert metrics["unanswerable_abstention"]["unanswerable_out_of_scope"]["rate"] == 0.0
    assert metrics["answerable_response"] == {
        "responded": 1,
        "total": 2,
        "rate": 0.5,
        "false_abstention_count": 1,
    }
    assert metrics["citation_validity"] == {"valid": 2, "total": 4, "rate": 0.5}
    assert metrics["gold_doc_citation"] == {"hits": 1, "total": 2, "rate": 0.5}


def test_ask_pipeline_cites_only_through_the_llm(tmp_path: Path) -> None:
    models = _FakeModels({"abstained": False, "answer": "Blue.", "citations": ["doc_widgets"]})
    llm = GeminiClient(
        model=DEFAULT_LLM_MODEL,
        cache_dir=tmp_path,
        max_calls=5,
        client=SimpleNamespace(models=models),
    )
    seen: dict[str, object] = {}

    def embedder(question: str) -> list[float]:
        seen["question"] = question
        return [0.1, 0.2]

    def retriever(query: str, vec: list[float], config: PipelineConfig) -> list[RetrievedChunk]:
        seen["vec"] = vec
        seen["k"] = config.top_k
        return [_chunk("doc_widgets", "Widgets are blue.")]

    result = answer_question("What color are widgets?", embedder=embedder, retriever=retriever, llm=llm)
    assert result.abstained is False
    assert result.citations == ["doc_widgets"]
    assert result.model == "gemini-3.8-flash-001"
    assert result.retrieved_chunks[0]["doc_id"] == "doc_widgets"
    assert result.retrieved_chunks[0]["text"] == "Widgets are blue."
    assert seen["k"] == 10
    assert "doc_widgets" in str(models.calls[0]["contents"])


def test_health_and_ask_endpoints_use_the_injected_pipeline() -> None:
    def fake_answer(question: str) -> dict[str, object]:
        return {
            "answer": f"echo {question}",
            "abstained": False,
            "citations": ["doc_widgets"],
            "retrieved_chunks": [{"doc_id": "doc_widgets", "text": "Widgets are blue."}],
            "model": "gemini-3.8-flash",
            "latency_ms": 4,
        }

    client = TestClient(create_app(answer_fn=fake_answer))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    asked = client.post("/ask", json={"question": "What color are widgets?"})
    assert asked.status_code == 200
    body = asked.json()
    assert body["answer"] == "echo What color are widgets?"
    assert body["abstained"] is False
    assert body["citations"] == ["doc_widgets"]
    assert body["model"] == "gemini-3.8-flash"
    assert body["retrieved_chunks"][0]["doc_id"] == "doc_widgets"
    blank = client.post("/ask", json={"question": "  "})
    assert blank.status_code == 422


def test_eval_writer_records_model_and_hashes(tmp_path: Path) -> None:
    dataset = tmp_path / "questions.jsonl"
    rows = [
        {
            "id": "q-1",
            "question": "What color are widgets?",
            "answerable": True,
            "split": "dev",
            "category": "single_fact",
            "reference_answer": "Blue.",
            "normalizer_version": "1.0.1",
            "gold_spans": [{"doc_id": "doc_widgets", "char_start": 0, "char_end": 4, "text_hash": "a" * 64, "group": 0}],
            "notes": "",
        }
    ]
    dataset.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"normalizer_version": "1.0.1"}), encoding="utf-8")

    def answer_fn(question: str) -> dict[str, object]:
        del question
        return {
            "answer": "Blue.",
            "abstained": False,
            "citations": ["doc_widgets"],
            "retrieved_chunks": [
                {"doc_id": "doc_widgets", "text": "Widgets are blue.", "score": 0.9, "chunk_id": 1}
            ],
            "model": "gemini-3.8-flash-001",
            "latency_ms": 3,
        }

    out_path, payload = evaluate_split(
        dataset_path=dataset,
        manifest_path=manifest,
        results_dir=tmp_path / "results",
        split="dev",
        answer_fn=answer_fn,
    )
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["model"] == "gemini-3.8-flash"
    assert saved["dataset_hash"]
    assert len(saved["config_hash"]) == 12
    assert saved["config"]["chunker"] == "heading"
    assert saved["config"]["chunk_size"] == 1024
    assert saved["config"]["top_k"] == 10
    assert saved["config"]["retrieval_mode"] == "dense"
    assert saved["config"]["temperature"] == 0.0
    assert "text" not in saved["results"][0]["retrieved"][0]
    assert payload["metrics"]["gold_doc_citation"]["hits"] == 1
