"""Search prints each doc_id with a short exact slice of the normalized doc."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.find_text import main


def _manifest(tmp_path: Path, doc_ids: list[str]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"documents": [{"doc_id": doc_id} for doc_id in doc_ids]}),
        encoding="utf-8",
    )
    return path


def test_find_text_prints_original_case_snippet_around_match(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    body = ("alpha " * 40) + "bright cobalt blue" + (" omega" * 40)
    (processed / "doc_a.txt").write_text(body, encoding="utf-8")
    (processed / "doc_b.txt").write_text("Nothing about paint here.\n", encoding="utf-8")
    manifest = _manifest(tmp_path, ["doc_b", "doc_a"])

    rc = main(["COBALT", "--processed-dir", str(processed), "--manifest", str(manifest)])

    captured = capsys.readouterr()
    assert rc == 0
    assert "doc_b" not in captured.out
    assert captured.out.endswith("1 match\n")
    snippet = captured.out.splitlines()[1]
    assert snippet in body
    assert "bright cobalt blue" in snippet
    match_at = snippet.index("bright cobalt blue")
    assert match_at >= 40
    assert len(snippet) - (match_at + len("bright cobalt blue")) >= 40
    assert len(snippet) <= len("bright cobalt blue") + 280
    assert snippet != body.strip()


def test_find_text_is_literal_and_reports_every_match_in_manifest_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "doc_a.txt").write_text(
        "See cobalt here. " + ("pad " * 30) + "And cobalt again.\n",
        encoding="utf-8",
    )
    (processed / "doc_b.txt").write_text(
        "Use section 1.2 for paint. "
        + ("pad " * 50)
        + "Also see 1X2 which is unrelated.\n",
        encoding="utf-8",
    )
    manifest = _manifest(tmp_path, ["doc_b", "doc_a"])

    rc = main(["cobalt", "--processed-dir", str(processed), "--manifest", str(manifest)])
    cobalt_out = capsys.readouterr().out
    assert rc == 0
    assert cobalt_out.endswith("2 matches\n")
    headers = [line for line in cobalt_out.splitlines() if line == "doc_a"]
    assert headers == ["doc_a", "doc_a"]
    assert "See cobalt here." in cobalt_out
    assert "And cobalt again." in cobalt_out

    rc_dot = main(["1.2", "--processed-dir", str(processed), "--manifest", str(manifest)])
    dot_out = capsys.readouterr().out
    assert rc_dot == 0
    assert "doc_b" in dot_out
    assert "1.2" in dot_out
    assert "1X2" not in dot_out
    assert dot_out.endswith("1 match\n")


def test_find_text_exits_nonzero_when_nothing_matches_or_term_is_blank(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "doc_a.txt").write_text("Widgets are blue.\n", encoding="utf-8")
    manifest = _manifest(tmp_path, ["doc_a"])

    missing = main(["zzznomatch", "--processed-dir", str(processed), "--manifest", str(manifest)])
    missing_cap = capsys.readouterr()
    assert missing == 1
    assert missing_cap.out == ""
    assert "No matches" in missing_cap.err

    blank = main(["   ", "--processed-dir", str(processed), "--manifest", str(manifest)])
    blank_cap = capsys.readouterr()
    assert blank == 1
    assert blank_cap.out == ""
    assert "Search term" in blank_cap.err


def test_find_text_errors_when_normalized_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    manifest = _manifest(tmp_path, ["doc_missing"])

    rc = main(["paint", "--processed-dir", str(processed), "--manifest", str(manifest)])

    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "doc_missing" in captured.err
