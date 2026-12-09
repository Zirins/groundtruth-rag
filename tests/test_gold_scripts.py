"""Synthetic unit tests for scripts/make_gold_span.py and scripts/validate_gold.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.make_gold_span import find_gold_span
from scripts.make_gold_span import main as make_main
from scripts.validate_gold import GoldValidationError, validate_dataset
from scripts.validate_gold import main as validate_main


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _setup_synthetic_corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    processed_dir = tmp_path / "processed"
    dataset_dir = tmp_path / "dataset"
    manifest_path = tmp_path / "manifest.json"
    processed_dir.mkdir()
    dataset_dir.mkdir()

    doc_a = (
        "# Widget Policy\n\n"
        "All widgets must be painted blue before inspection.\n"
        "Duplicate phrase here.\n"
        "Duplicate phrase here.\n"
    )
    doc_b = "# Widget Addendum\n\nWidgets require blue paint prior to review.\n"
    (processed_dir / "doc_a.txt").write_bytes(doc_a.encode("utf-8"))
    (processed_dir / "doc_b.txt").write_bytes(doc_b.encode("utf-8"))

    manifest = {
        "normalizer_version": "1.0.0",
        "documents": [
            {"doc_id": "doc_a", "sha256_normalized": _sha256(doc_a)},
            {"doc_id": "doc_b", "sha256_normalized": _sha256(doc_b)},
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return processed_dir, dataset_dir, manifest_path


def test_make_gold_span_success_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    processed_dir, _, _ = _setup_synthetic_corpus(tmp_path)

    span = "All widgets must be painted blue before inspection."
    entry = find_gold_span("doc_a", span, processed_dir=processed_dir)
    doc_a_text = (processed_dir / "doc_a.txt").read_text(encoding="utf-8")
    assert doc_a_text[entry["char_start"] : entry["char_end"]] == span
    assert entry["text_hash"] == _sha256(span)

    with pytest.raises(ValueError, match="not found"):
        find_gold_span("doc_a", "This text does not exist.", processed_dir=processed_dir)

    with pytest.raises(ValueError, match="Ambiguous span"):
        find_gold_span("doc_a", "Duplicate phrase here.", processed_dir=processed_dir)

    with pytest.raises(FileNotFoundError):
        find_gold_span("missing_doc", span, processed_dir=processed_dir)

    rc = make_main(["--doc-id", "doc_a", "--span", span, "--processed-dir", str(processed_dir)])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed == entry


def test_validate_gold_passes_on_empty_and_valid_dataset(tmp_path: Path) -> None:
    processed_dir, dataset_dir, manifest_path = _setup_synthetic_corpus(tmp_path)
    jsonl_path = dataset_dir / "questions.jsonl"
    jsonl_path.write_text("", encoding="utf-8")

    rows, spans, ver = validate_dataset(dataset_dir, processed_dir, manifest_path)
    assert (rows, spans, ver) == (0, 0, "1.0.0")

    span_a = find_gold_span(
        "doc_a",
        "All widgets must be painted blue before inspection.",
        processed_dir=processed_dir,
    )
    span_b = find_gold_span(
        "doc_b",
        "Widgets require blue paint prior to review.",
        processed_dir=processed_dir,
    )
    row1 = {
        "id": "q-001",
        "question": "What color must widgets be painted?",
        "answerable": True,
        "split": "dev",
        "normalizer_version": "1.0.0",
        "gold_spans": [span_a, span_b],
        "notes": "Synthetic multi-source overlap check",
    }
    row2 = {
        "id": "q-002",
        "question": "What is the widget weight limit?",
        "answerable": False,
        "split": "test",
        "normalizer_version": "1.0.0",
        "gold_spans": [],
        "notes": "Unanswerable synthetic question",
    }
    jsonl_path.write_text(json.dumps(row1) + "\n" + json.dumps(row2) + "\n", encoding="utf-8")

    rows, spans, ver = validate_dataset(dataset_dir, processed_dir, manifest_path)
    assert (rows, spans, ver) == (2, 2, "1.0.0")
    assert validate_main([
        "--dataset-dir",
        str(dataset_dir),
        "--processed-dir",
        str(processed_dir),
        "--manifest",
        str(manifest_path),
    ]) == 0


def test_validate_gold_fails_loudly_on_mismatches(tmp_path: Path) -> None:
    processed_dir, dataset_dir, manifest_path = _setup_synthetic_corpus(tmp_path)
    jsonl_path = dataset_dir / "questions.jsonl"
    span_a = find_gold_span(
        "doc_a",
        "All widgets must be painted blue before inspection.",
        processed_dir=processed_dir,
    )

    base_row = {
        "id": "q-001",
        "question": "What color must widgets be painted?",
        "answerable": True,
        "split": "dev",
        "normalizer_version": "1.0.0",
        "gold_spans": [span_a],
        "notes": "",
    }

    # 1. Wrong normalizer version
    bad_ver = dict(base_row, normalizer_version="2.0.0")
    jsonl_path.write_text(json.dumps(bad_ver) + "\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="normalizer_version mismatch"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 2. Shifted char_start -> text_hash mismatch
    bad_offset = dict(base_row, gold_spans=[dict(span_a, char_start=span_a["char_start"] + 1)])
    jsonl_path.write_text(json.dumps(bad_offset) + "\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="span hash mismatch"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 3. Prohibited raw text key inside span
    bad_raw = dict(base_row, gold_spans=[dict(span_a, text="raw leak")])
    jsonl_path.write_text(json.dumps(bad_raw) + "\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="must not store raw text"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 4. Normalized doc changed without updating manifest
    jsonl_path.write_text(json.dumps(base_row) + "\n", encoding="utf-8")
    (processed_dir / "doc_a.txt").write_text("Modified text\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="hash mismatch vs manifest"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)
