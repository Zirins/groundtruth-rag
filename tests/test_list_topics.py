"""Topic list prints manifest order and headings from normalized docs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.list_topics import main


def _write_corpus(tmp_path: Path) -> tuple[Path, Path]:
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "doc_b.txt").write_text(
        "WIDGET ADDENDUM\n"
        "\n"
        "I. SCOPE\n"
        "\n"
        "This sentence is long enough that it must not be listed as a heading.\n"
        "\n"
        "Definitions\n"
        "\n"
        "A definition paragraph that explains a term in a full sentence.\n",
        encoding="utf-8",
    )
    (processed / "doc_a.txt").write_text(
        "# Widget Policy\n"
        "\n"
        "Widgets are blue.\n"
        "\n"
        "## Paint Rules\n"
        "\n"
        "### Friday Check\n"
        "\n"
        "Definitions\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "normalizer_version": "1.0.0",
                "documents": [{"doc_id": "doc_b"}, {"doc_id": "doc_a"}],
            }
        ),
        encoding="utf-8",
    )
    return processed, manifest_path


def test_list_topics_prints_manifest_order_and_headings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    processed, manifest_path = _write_corpus(tmp_path)

    rc = main(["--processed-dir", str(processed), "--manifest", str(manifest_path)])

    assert rc == 0
    assert capsys.readouterr().out == (
        "doc_b\n"
        "  WIDGET ADDENDUM\n"
        "  I. SCOPE\n"
        "  Definitions\n"
        "\n"
        "doc_a\n"
        "  # Widget Policy\n"
        "  ## Paint Rules\n"
        "  ### Friday Check\n"
        "\n"
        "2 documents\n"
    )


def test_list_topics_errors_when_normalized_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    processed, manifest_path = _write_corpus(tmp_path)
    manifest_path.write_text(
        json.dumps({"documents": [{"doc_id": "doc_b"}, {"doc_id": "doc_missing"}]}),
        encoding="utf-8",
    )

    rc = main(["--processed-dir", str(processed), "--manifest", str(manifest_path)])

    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "doc_missing" in captured.err
