"""Markdown inbox import resolves exact quotes to gold spans and drops the text."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.import_labels import ImportLabelsError, load_questions, main

ROOT = Path(__file__).resolve().parent.parent

DOC_A = (
    "# Widget Policy\n"
    "\n"
    "All standard widgets must be painted bright cobalt blue before Friday.\n"
)
DOC_B = (
    "# Widget Addendum\n"
    "\n"
    "Widgets require bright cobalt blue paint prior to review.\n"
    "Inspectors must sign form W-99\n"
    "at the end of the shift.\n"
    "Duplicate phrase here.\n"
    "Duplicate phrase here.\n"
)
PAINT = "painted bright cobalt blue"
FORM = "Inspectors must sign form W-99\nat the end of the shift."
HEADING_PASSAGE = (
    "# Widget Policy\n\nAll standard widgets must be painted bright cobalt blue before Friday."
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    processed = tmp_path / "processed"
    dataset = tmp_path / "dataset"
    processed.mkdir()
    dataset.mkdir()
    (processed / "doc_a.txt").write_text(DOC_A, encoding="utf-8")
    (processed / "doc_b.txt").write_text(DOC_B, encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "normalizer_version": "1.0.0",
                "documents": [
                    {"doc_id": "doc_a", "sha256_normalized": _sha256(DOC_A)},
                    {"doc_id": "doc_b", "sha256_normalized": _sha256(DOC_B)},
                ],
            }
        ),
        encoding="utf-8",
    )
    dataset_path = dataset / "questions.jsonl"
    dataset_path.write_text("", encoding="utf-8")
    return processed, manifest_path, dataset_path


def _args(
    inbox: Path, processed: Path, manifest_path: Path, dataset_path: Path, *, write: bool
) -> list[str]:
    argv = [
        "--inbox",
        str(inbox),
        "--processed-dir",
        str(processed),
        "--manifest",
        str(manifest_path),
        "--dataset",
        str(dataset_path),
    ]
    if write:
        argv.append("--write")
    return argv


def test_import_resolves_required_alternatives_and_multiline_quotes(tmp_path: Path) -> None:
    processed, manifest_path, dataset_path = _write_corpus(tmp_path)
    inbox = tmp_path / "inbox.md"
    inbox.write_text(
        "# ignore this preamble\n"
        "not a question\n"
        "---\n"
        "id: q-both\n"
        "split: dev\n"
        "category: multi_passage\n"
        "question: What color are widgets and which form is signed?\n"
        "answerable: yes\n"
        "reference_answer: Widgets are cobalt blue, and inspectors sign form W-99.\n"
        "\n"
        "doc_id: doc_a\n"
        "PASSAGE:\n"
        f"{HEADING_PASSAGE}\n"
        "END PASSAGE\n"
        "\n"
        "doc_id: doc_b\n"
        "PASSAGE:\n"
        "Inspectors must sign form W-99\n"
        "at the end of the shift.\n"
        "END PASSAGE\n"
        "---\n"
        "id: q-alt\n"
        "split: test\n"
        "category: overlap_dup\n"
        "question: Which page states the paint color?\n"
        "answerable: yes\n"
        "reference_answer: The policy or the addendum states the color.\n"
        "notes: either page is enough\n"
        "\n"
        "doc_id: doc_a\n"
        f"PASSAGE: {PAINT}\n"
        "\n"
        "OR\n"
        "\n"
        "doc_id: doc_b\n"
        "PASSAGE: bright cobalt blue paint\n"
        "---\n"
        "id: q-none\n"
        "split: dev\n"
        "category: unanswerable_out_of_scope\n"
        "question: What is the maximum widget weight?\n"
        "answerable: no\n"
        "reference_answer:\n",
        encoding="utf-8",
    )

    rows = load_questions(inbox, processed, manifest_path, dataset_path)

    assert [row["id"] for row in rows] == ["q-both", "q-alt", "q-none"]
    both, alt, none = rows
    assert both["notes"] == ""
    assert [span["group"] for span in both["gold_spans"]] == [0, 0]
    heading_span, form_span = both["gold_spans"]
    assert DOC_A[heading_span["char_start"] : heading_span["char_end"]] == HEADING_PASSAGE
    assert heading_span["text_hash"] == _sha256(HEADING_PASSAGE)
    assert heading_span["char_start"] == 0
    assert DOC_B[form_span["char_start"] : form_span["char_end"]] == FORM
    assert form_span["text_hash"] == _sha256(FORM)
    assert form_span["doc_id"] == "doc_b"
    assert [span["group"] for span in alt["gold_spans"]] == [0, 1]
    assert alt["notes"] == "either page is enough"
    paint_span = alt["gold_spans"][0]
    assert DOC_A[paint_span["char_start"] : paint_span["char_end"]] == PAINT
    assert paint_span["text_hash"] == _sha256(PAINT)
    assert none["answerable"] is False
    assert none["reference_answer"] == ""
    assert none["gold_spans"] == []
    assert none["normalizer_version"] == "1.0.0"
    for row in rows:
        assert "passage" not in row
        assert "gold_passage" not in row
        for span in row["gold_spans"]:
            assert set(span) == {"doc_id", "char_start", "char_end", "text_hash", "group"}


def test_import_dry_run_does_not_write_and_write_appends(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    processed, manifest_path, dataset_path = _write_corpus(tmp_path)
    old_span_text = "bright cobalt blue paint"
    old_start = DOC_B.index(old_span_text)
    old_row = {
        "id": "q-old",
        "question": "Where does the addendum mention paint?",
        "answerable": True,
        "split": "dev",
        "category": "single_fact",
        "reference_answer": "The addendum mentions the paint color.",
        "normalizer_version": "1.0.0",
        "gold_spans": [
            {
                "doc_id": "doc_b",
                "char_start": old_start,
                "char_end": old_start + len(old_span_text),
                "text_hash": _sha256(old_span_text),
                "group": 0,
            }
        ],
        "notes": "already labeled",
    }
    original = json.dumps(old_row, ensure_ascii=False)
    dataset_path.write_text(original, encoding="utf-8")  # no trailing newline
    inbox = tmp_path / "inbox.md"
    inbox.write_text(
        "---\n"
        "id: q-new\n"
        "split: test\n"
        "category: single_fact\n"
        "question: What café rule applies to widget paint?\n"
        "answerable: yes\n"
        "reference_answer: Standard widgets are painted cobalt blue.\n"
        "doc_id: doc_a\n"
        f"PASSAGE: {PAINT}\n",
        encoding="utf-8",
    )

    dry = main(_args(inbox, processed, manifest_path, dataset_path, write=False))
    dry_out = capsys.readouterr().out
    assert dry == 0
    assert "DRY RUN" in dry_out
    assert "q-new" in dry_out
    assert dataset_path.read_text(encoding="utf-8") == original

    written = main(_args(inbox, processed, manifest_path, dataset_path, write=True))
    assert written == 0
    stored = dataset_path.read_text(encoding="utf-8")
    assert stored.startswith(original + "\n")
    saved = [json.loads(line) for line in stored.splitlines()]
    assert [row["id"] for row in saved] == ["q-old", "q-new"]
    assert "café" in stored
    assert PAINT not in stored
    assert "char_start" in stored


def test_import_errors_leave_the_dataset_unchanged(tmp_path: Path) -> None:
    processed, manifest_path, dataset_path = _write_corpus(tmp_path)
    dataset_path.write_text('{"id": "q-old"}\n', encoding="utf-8")
    before = dataset_path.read_bytes()

    missing = tmp_path / "missing.md"
    missing.write_text(
        "---\n"
        "id: q-miss\n"
        "split: dev\n"
        "category: single_fact\n"
        "question: What color are widgets?\n"
        "answerable: yes\n"
        "reference_answer: They are cobalt blue.\n"
        "doc_id: doc_a\n"
        "PASSAGE: this sentence is not in the document\n",
        encoding="utf-8",
    )
    with pytest.raises(ImportLabelsError, match="q-miss"):
        load_questions(missing, processed, manifest_path, dataset_path)

    ambiguous = tmp_path / "ambiguous.md"
    ambiguous.write_text(
        "---\n"
        "id: q-dup\n"
        "split: dev\n"
        "category: single_fact\n"
        "question: Which duplicate line is the label?\n"
        "answerable: yes\n"
        "reference_answer: The phrase appears twice.\n"
        "doc_id: doc_b\n"
        "PASSAGE: Duplicate phrase here.\n",
        encoding="utf-8",
    )
    with pytest.raises(ImportLabelsError, match="Ambiguous"):
        load_questions(ambiguous, processed, manifest_path, dataset_path)

    placeholder = tmp_path / "placeholder.md"
    placeholder.write_text(
        "---\n"
        "id: <id>\n"
        "split: <dev or test>\n"
        "category: <category>\n"
        "question: <question>\n"
        "answerable: <yes or no>\n"
        "reference_answer: <paraphrase>\n"
        "doc_id: <doc_id>\n"
        "PASSAGE: <exact quote>\n",
        encoding="utf-8",
    )
    with pytest.raises(ImportLabelsError, match="placeholder"):
        load_questions(placeholder, processed, manifest_path, dataset_path)

    too_long = tmp_path / "long.md"
    too_long.write_text(
        "---\n"
        "id: q-long\n"
        "split: dev\n"
        "category: single_fact\n"
        "question: What color are widgets?\n"
        "answerable: yes\n"
        "reference_answer: " + " ".join(["word"] * 41) + "\n"
        "doc_id: doc_a\n"
        f"PASSAGE: {PAINT}\n",
        encoding="utf-8",
    )
    with pytest.raises(ImportLabelsError, match="40 words"):
        load_questions(too_long, processed, manifest_path, dataset_path)

    assert dataset_path.read_bytes() == before
    rc = main(_args(missing, processed, manifest_path, dataset_path, write=True))
    assert rc == 1
    assert dataset_path.read_bytes() == before


def test_template_is_rejected_until_placeholders_are_replaced(tmp_path: Path) -> None:
    processed, manifest_path, dataset_path = _write_corpus(tmp_path)
    template = ROOT / "evals" / "dataset" / "labeling_inbox.template.md"

    with pytest.raises(ImportLabelsError, match="placeholder"):
        load_questions(template, processed, manifest_path, dataset_path)
