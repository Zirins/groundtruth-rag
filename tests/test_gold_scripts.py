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
        "All standard widgets manufactured in Building Four must be painted bright cobalt blue "
        "before passing final quality inspection on Fridays.\n"
        "Duplicate phrase here.\n"
        "Duplicate phrase here.\n"
    )
    doc_b = (
        "# Widget Addendum\n\n"
        "Widgets require bright cobalt blue paint prior to final review.\n"
        "Inspectors must sign form W-99 at the end of the shift.\n"
    )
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


def test_make_gold_span_success_group_and_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    processed_dir, _, _ = _setup_synthetic_corpus(tmp_path)

    span = "All standard widgets manufactured in Building Four must be painted bright cobalt blue"
    entry = find_gold_span("doc_a", span, processed_dir=processed_dir)
    doc_a_text = (processed_dir / "doc_a.txt").read_text(encoding="utf-8")
    assert doc_a_text[entry["char_start"] : entry["char_end"]] == span
    assert entry["text_hash"] == _sha256(span)
    assert entry["group"] == 0

    entry_g2 = find_gold_span("doc_a", span, processed_dir=processed_dir, group=2)
    assert entry_g2["group"] == 2

    with pytest.raises(ValueError, match="non-negative integer"):
        find_gold_span("doc_a", span, processed_dir=processed_dir, group=-1)

    with pytest.raises(ValueError, match="not found"):
        find_gold_span("doc_a", "This text does not exist.", processed_dir=processed_dir)

    with pytest.raises(ValueError, match="Ambiguous span"):
        find_gold_span("doc_a", "Duplicate phrase here.", processed_dir=processed_dir)

    with pytest.raises(FileNotFoundError):
        find_gold_span("missing_doc", span, processed_dir=processed_dir)

    rc = make_main([
        "--doc-id",
        "doc_a",
        "--span",
        span,
        "--group",
        "1",
        "--processed-dir",
        str(processed_dir),
    ])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed["group"] == 1
    assert printed["text_hash"] == entry["text_hash"]


def test_validate_gold_passes_on_empty_and_valid_dataset(tmp_path: Path) -> None:
    processed_dir, dataset_dir, manifest_path = _setup_synthetic_corpus(tmp_path)
    jsonl_path = dataset_dir / "questions.jsonl"
    jsonl_path.write_text("", encoding="utf-8")

    rows, spans, ver = validate_dataset(dataset_dir, processed_dir, manifest_path)
    assert (rows, spans, ver) == (0, 0, "1.0.0")

    span_a = find_gold_span(
        "doc_a",
        "All standard widgets manufactured in Building Four must be painted bright cobalt blue",
        processed_dir=processed_dir,
        group=0,
    )
    span_b = find_gold_span(
        "doc_b",
        "Widgets require bright cobalt blue paint prior to final review.",
        processed_dir=processed_dir,
        group=1,
    )
    span_b_form = find_gold_span(
        "doc_b",
        "Inspectors must sign form W-99 at the end of the shift.",
        processed_dir=processed_dir,
        group=0,
    )
    # Alternative groups (group 0 vs group 1) for overlap_dup
    row1 = {
        "id": "q-001",
        "question": "What paint color is required for standard widgets?",
        "answerable": True,
        "split": "dev",
        "category": "overlap_dup",
        "reference_answer": "Standard widgets need bright cobalt blue paint before inspection.",
        "normalizer_version": "1.0.0",
        "gold_spans": [span_a, span_b],
        "notes": "Synthetic overlap_dup with alternative groups",
    }
    # Same group (group 0) when multiple spans are all required
    row2 = {
        "id": "q-002",
        "question": "What color must widgets be and which form must inspectors sign?",
        "answerable": True,
        "split": "dev",
        "category": "multi_passage",
        "reference_answer": "Widgets need cobalt blue paint, and inspectors sign form W-99.",
        "normalizer_version": "1.0.0",
        "gold_spans": [span_a, span_b_form],
        "notes": "Both spans share group 0",
    }
    row3 = {
        "id": "q-003",
        "question": "What is the maximum allowed widget weight?",
        "answerable": False,
        "split": "test",
        "category": "unanswerable_out_of_scope",
        "reference_answer": "",
        "normalizer_version": "1.0.0",
        "gold_spans": [],
        "notes": "Unanswerable synthetic question",
    }
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in (row1, row2, row3)) + "\n",
        encoding="utf-8",
    )

    rows, spans, ver = validate_dataset(dataset_dir, processed_dir, manifest_path)
    assert (rows, spans, ver) == (3, 4, "1.0.0")
    assert validate_main([
        "--dataset-dir",
        str(dataset_dir),
        "--processed-dir",
        str(processed_dir),
        "--manifest",
        str(manifest_path),
    ]) == 0


def test_validate_gold_fails_loudly_on_schema_and_hash_errors(tmp_path: Path) -> None:
    processed_dir, dataset_dir, manifest_path = _setup_synthetic_corpus(tmp_path)
    jsonl_path = dataset_dir / "questions.jsonl"
    span_a = find_gold_span(
        "doc_a",
        "All standard widgets manufactured in Building Four must be painted bright cobalt blue",
        processed_dir=processed_dir,
    )

    base_row = {
        "id": "q-001",
        "question": "What paint color is required for standard widgets?",
        "answerable": True,
        "split": "dev",
        "category": "single_fact",
        "reference_answer": "Standard widgets need cobalt blue paint.",
        "normalizer_version": "1.0.0",
        "gold_spans": [span_a],
        "notes": "",
    }

    # 1. Invalid category enum
    jsonl_path.write_text(json.dumps(dict(base_row, category="bogus")) + "\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="invalid 'category'"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 2. Category/answerable mismatch
    jsonl_path.write_text(
        json.dumps(dict(base_row, category="unanswerable_near_miss")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(GoldValidationError, match="requires answerable=false"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    jsonl_path.write_text(
        json.dumps(
            dict(
                base_row,
                answerable=False,
                category="single_fact",
                reference_answer="",
                gold_spans=[],
            )
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(GoldValidationError, match="requires answerable=true"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 3. reference_answer validation (empty when answerable, non-empty when unanswerable, >40 words, pasted passage)
    jsonl_path.write_text(json.dumps(dict(base_row, reference_answer="")) + "\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="requires non-empty reference_answer"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    jsonl_path.write_text(
        json.dumps(
            dict(
                base_row,
                answerable=False,
                category="unanswerable_near_miss",
                reference_answer="Not allowed",
                gold_spans=[],
            )
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(GoldValidationError, match="must have empty reference_answer"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    too_long = " ".join(["word"] * 41)
    jsonl_path.write_text(json.dumps(dict(base_row, reference_answer=too_long)) + "\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="exceeds 40 words"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    pasted = "All standard widgets manufactured in Building Four must be painted bright cobalt blue before passing final quality inspection on Fridays."
    jsonl_path.write_text(json.dumps(dict(base_row, reference_answer=pasted)) + "\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="pasted passage|long"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 4. Invalid group on span
    jsonl_path.write_text(
        json.dumps(dict(base_row, gold_spans=[dict(span_a, group=-1)])) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(GoldValidationError, match="group must be a non-negative int"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 5. Wrong normalizer version
    jsonl_path.write_text(json.dumps(dict(base_row, normalizer_version="2.0.0")) + "\n", encoding="utf-8")
    with pytest.raises(GoldValidationError, match="normalizer_version mismatch"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 6. Shifted char_start -> text_hash mismatch
    jsonl_path.write_text(
        json.dumps(dict(base_row, gold_spans=[dict(span_a, char_start=span_a["char_start"] + 1)])) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(GoldValidationError, match="span hash mismatch"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)

    # 7. Prohibited raw text key inside span
    jsonl_path.write_text(
        json.dumps(dict(base_row, gold_spans=[dict(span_a, text="raw leak")])) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(GoldValidationError, match="must not store raw text"):
        validate_dataset(dataset_dir, processed_dir, manifest_path)
