"""Synthetic tests for localhost-only scripts/label_tool.py."""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from scripts.label_tool import LabelStore, make_server


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _setup_store(tmp_path: Path) -> LabelStore:
    processed_dir = tmp_path / "processed"
    dataset_path = tmp_path / "dataset" / "questions.jsonl"
    manifest_path = tmp_path / "manifest.json"
    processed_dir.mkdir(parents=True)
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_text("", encoding="utf-8")

    doc_text = "# Widget Policy\n\nAll widgets must be painted cobalt blue before inspection.\n"
    (processed_dir / "doc_a.txt").write_bytes(doc_text.encode("utf-8"))
    manifest = {
        "normalizer_version": "1.0.1",
        "documents": [
            {
                "doc_id": "doc_a",
                "title": "Widget Policy",
                "word_count": len(doc_text.split()),
                "academic_year": "2026-27",
                "sha256_normalized": _sha256(doc_text),
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return LabelStore(dataset_path=dataset_path, processed_dir=processed_dir, manifest_path=manifest_path)


def test_make_server_rejects_non_localhost(tmp_path: Path) -> None:
    store = _setup_store(tmp_path)
    with pytest.raises(ValueError, match="localhost"):
        make_server(store, host="0.0.0.0", port=0)


def test_label_tool_http_flow_create_edit_delete_and_validate(tmp_path: Path) -> None:
    store = _setup_store(tmp_path)
    server = make_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def req_json(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    try:
        # 1. List docs and fetch doc text
        status, docs = req_json("GET", "/api/docs")
        assert status == 200
        assert docs["normalizer_version"] == "1.0.1"
        assert docs["documents"][0]["doc_id"] == "doc_a"

        status, doc = req_json("GET", "/api/doc/doc_a")
        assert status == 200
        assert "cobalt blue" in doc["text"]

        # 2. Compute gold span
        status, span = req_json(
            "POST",
            "/api/span",
            {"doc_id": "doc_a", "span": "All widgets must be painted cobalt blue before inspection.", "group": 0},
        )
        assert status == 200
        assert span["group"] == 0
        assert span["doc_id"] == "doc_a"
        assert span["slice_preview"] == "All widgets must be painted cobalt blue before inspection."
        stored_span = {k: span[k] for k in ("doc_id", "char_start", "char_end", "text_hash", "group")}

        # 3. Invalid save is rejected and does not modify questions.jsonl
        bad_entry = {
            "id": "q-1",
            "question": "What color?",
            "answerable": True,
            "split": "dev",
            "category": "unanswerable_near_miss",
            "reference_answer": "Cobalt blue.",
            "gold_spans": [stored_span],
            "notes": "",
        }
        status, err = req_json("POST", "/api/entries", bad_entry)
        assert status == 400
        assert "requires answerable=false" in err["error"]
        assert store.read_entries() == []

        # 4. Valid save appends and updates counts
        good_entry = dict(bad_entry, category="single_fact")
        status, res = req_json("POST", "/api/entries", good_entry)
        assert status == 200
        assert res["counts"] == {"total": 1, "answerable": 1, "unanswerable": 0, "dev": 1, "test": 0}

        # 5. Edit entry (switch to test split)
        edited = dict(good_entry, split="test", notes="updated")
        status, res = req_json("PUT", "/api/entries/q-1", edited)
        assert status == 200
        assert res["counts"] == {"total": 1, "answerable": 1, "unanswerable": 0, "dev": 0, "test": 1}

        # 6. Delete entry
        status, res = req_json("DELETE", "/api/entries/q-1")
        assert status == 200
        assert res["counts"]["total"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_label_tool_round_trip_special_characters_and_newlines(tmp_path: Path) -> None:
    """Browser-highlighted spans with newlines, blank lines, tables, curly quotes, and non-ASCII round-trip exactly."""
    processed_dir = tmp_path / "processed"
    dataset_path = tmp_path / "dataset" / "questions.jsonl"
    manifest_path = tmp_path / "manifest.json"
    processed_dir.mkdir(parents=True)
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_text("", encoding="utf-8")

    rich_doc = (
        "# Café Policy — Section §1\n\n"
        "A student’s “primary” widget must pass review.\n\n"
        "Item # | Title | Units\n"
        "WD 101 | Café Widget Design | 1/3\n"
        "WD 202 | Advanced Résumé Widgets | 2/3\n"
    )
    (processed_dir / "doc_rich.txt").write_bytes(rich_doc.encode("utf-8"))
    manifest = {
        "normalizer_version": "1.0.1",
        "documents": [
            {
                "doc_id": "doc_rich",
                "title": "Café Policy",
                "word_count": len(rich_doc.split()),
                "academic_year": "2026-27",
                "sha256_normalized": _sha256(rich_doc),
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    store = LabelStore(dataset_path=dataset_path, processed_dir=processed_dir, manifest_path=manifest_path)

    server = make_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    selections = [
        # Newlines + blank line + curly quotes/apostrophes
        "# Café Policy — Section §1\n\nA student’s “primary” widget must pass review.",
        # Browser CRLF selection over pipe-delimited table rows + non-ASCII
        "Item # | Title | Units\r\nWD 101 | Café Widget Design | 1/3\r\nWD 202 | Advanced Résumé Widgets | 2/3",
    ]

    try:
        for sel in selections:
            req = urllib.request.Request(
                base + "/api/span",
                data=json.dumps({"doc_id": "doc_rich", "span": sel, "group": 0}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))

            expected = sel.replace("\r\n", "\n")
            sliced = rich_doc[data["char_start"] : data["char_end"]]
            assert sliced == expected
            assert data["slice_preview"] == expected
            assert data["text_hash"] == _sha256(expected)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
