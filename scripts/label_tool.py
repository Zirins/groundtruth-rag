"""Localhost-only web UI for labeling evals/dataset/questions.jsonl against frozen normalized docs."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.make_gold_span import find_gold_span
from scripts.validate_gold import (
    ANSWERABLE_CATEGORIES,
    UNANSWERABLE_CATEGORIES,
    GoldValidationError,
    validate_dataset,
)

DEFAULT_DATASET_PATH = ROOT_DIR / "evals" / "dataset" / "questions.jsonl"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_MANIFEST_PATH = ROOT_DIR / "data" / "manifest.json"
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost"})


class LabelStore:
    """File-backed store for evals/dataset/questions.jsonl that validates every write."""

    def __init__(
        self,
        dataset_path: Path = DEFAULT_DATASET_PATH,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
    ) -> None:
        self.dataset_path = dataset_path
        self.processed_dir = processed_dir
        self.manifest_path = manifest_path

    def load_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def list_docs(self) -> dict[str, Any]:
        manifest = self.load_manifest()
        docs = [
            {
                "doc_id": d["doc_id"],
                "title": d.get("title", d["doc_id"]),
                "word_count": d.get("word_count", 0),
                "academic_year": d.get("academic_year", ""),
            }
            for d in manifest.get("documents", [])
        ]
        return {
            "normalizer_version": manifest["normalizer_version"],
            "documents": docs,
        }

    def get_doc_text(self, doc_id: str) -> str:
        if not doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        doc_path = self.processed_dir / f"{doc_id}.txt"
        if not doc_path.exists():
            raise FileNotFoundError(f"Document not found: {doc_id}")
        return doc_path.read_text(encoding="utf-8")

    def read_entries(self) -> list[dict[str, Any]]:
        if not self.dataset_path.exists():
            return []
        raw = self.dataset_path.read_text(encoding="utf-8")
        if not raw.strip():
            return []
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    @staticmethod
    def compute_counts(entries: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "total": len(entries),
            "answerable": sum(1 for e in entries if e.get("answerable") is True),
            "unanswerable": sum(1 for e in entries if e.get("answerable") is False),
            "dev": sum(1 for e in entries if e.get("split") == "dev"),
            "test": sum(1 for e in entries if e.get("split") == "test"),
        }

    def _validate_and_write(self, entries: list[dict[str, Any]]) -> dict[str, int]:
        serialized = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dataset_dir = Path(tmpdir)
            (tmp_dataset_dir / self.dataset_path.name).write_text(serialized, encoding="utf-8")
            validate_dataset(
                dataset_dir=tmp_dataset_dir,
                processed_dir=self.processed_dir,
                manifest_path=self.manifest_path,
            )
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset_path.write_text(serialized, encoding="utf-8")
        return self.compute_counts(entries)

    def upsert_entry(self, entry: dict[str, Any], *, original_id: str | None = None) -> dict[str, int]:
        manifest = self.load_manifest()
        entry_with_ver = dict(entry)
        entry_with_ver["normalizer_version"] = manifest["normalizer_version"]

        entries = self.read_entries()
        if original_id is not None:
            idx = next((i for i, e in enumerate(entries) if e.get("id") == original_id), None)
            if idx is None:
                raise KeyError(f"Entry id not found: {original_id!r}")
            entries[idx] = entry_with_ver
        else:
            entries.append(entry_with_ver)
        return self._validate_and_write(entries)

    def delete_entry(self, entry_id: str) -> dict[str, int]:
        entries = self.read_entries()
        kept = [e for e in entries if e.get("id") != entry_id]
        if len(kept) == len(entries):
            raise KeyError(f"Entry id not found: {entry_id!r}")
        return self._validate_and_write(kept)


_INDEX_HTML = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>groundtruth-rag — Local Labeling Tool</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #f6f7f9; color: #1b1f23; }}
  header {{ background: #1f2937; color: #fff; padding: 10px 16px; display: flex; justify-content: space-between; align-items: center; }}
  .counters span {{ margin-left: 12px; background: #374151; padding: 4px 8px; border-radius: 4px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; padding: 16px; }}
  .card {{ background: #fff; border: 1px solid #d1d5db; border-radius: 6px; padding: 14px; }}
  pre#docText {{ white-space: pre-wrap; word-wrap: break-word; max-height: 58vh; overflow-y: auto; background: #f9fafb; border: 1px solid #e5e7eb; padding: 12px; font-size: 13px; line-height: 1.5; }}
  label {{ display: block; font-size: 13px; font-weight: 600; margin-top: 8px; }}
  input, select, textarea {{ width: 100%; box-sizing: border-box; padding: 6px 8px; margin-top: 3px; border: 1px solid #cbd5e1; border-radius: 4px; font-size: 13px; }}
  button {{ cursor: pointer; padding: 6px 12px; border-radius: 4px; border: 1px solid #1f2937; background: #1f2937; color: #fff; font-size: 13px; }}
  button.secondary {{ background: #fff; color: #1f2937; }}
  button.danger {{ background: #b91c1c; border-color: #b91c1c; }}
  .row {{ display: flex; gap: 8px; align-items: center; margin-top: 8px; }}
  .span-chip {{ background: #eef2ff; border: 1px solid #c7d2fe; padding: 6px 8px; border-radius: 4px; margin-top: 6px; display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-family: monospace; }}
  .msg {{ margin-top: 8px; padding: 8px; border-radius: 4px; font-size: 13px; display: none; }}
  .msg.err {{ display: block; background: #fee2e2; color: #991b1b; }}
  .msg.ok {{ display: block; background: #dcfce7; color: #166534; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ text-align: left; border-bottom: 1px solid #e5e7eb; padding: 6px; }}
</style>
</head>
<body>
<header>
  <strong>groundtruth-rag — Local Labeling Tool (127.0.0.1 only)</strong>
  <div class="counters">
    <span id="cNorm">normalizer: -</span>
    <span id="cTotal">total: 0</span>
    <span id="cAns">answerable: 0</span>
    <span id="cUnans">unanswerable: 0</span>
    <span id="cDev">dev: 0</span>
    <span id="cTest">test: 0</span>
  </div>
</header>

<div class="grid">
  <div class="card">
    <label for="docSelect">1. Pick normalized document</label>
    <select id="docSelect"></select>
    <div class="row">
      <label style="margin:0;width:auto;">Group:</label>
      <input id="spanGroup" type="number" min="0" value="0" style="width:70px;margin:0;">
      <button type="button" id="addSpanBtn">Add Selected Passage</button>
    </div>
    <p style="font-size:12px;color:#4b5563;margin:6px 0;">Highlight a unique passage below, then click "Add Selected Passage". Same group = AND; different groups = OR.</p>
    <pre id="docText"></pre>
  </div>

  <div class="card">
    <form id="entryForm">
      <input type="hidden" id="editingId" value="">
      <div class="row">
        <div style="flex:1;">
          <label for="qid">Question ID</label>
          <input id="qid" required>
        </div>
        <div style="flex:1;">
          <label for="split">Split</label>
          <select id="split">
            <option value="dev">dev</option>
            <option value="test">test</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div style="flex:1;">
          <label for="answerable">Answerable</label>
          <select id="answerable">
            <option value="true">true</option>
            <option value="false">false</option>
          </select>
        </div>
        <div style="flex:1.5;">
          <label for="category">Category</label>
          <select id="category"></select>
        </div>
      </div>
      <label for="question">Question</label>
      <textarea id="question" rows="2" required></textarea>
      <label for="refAnswer">Reference Answer (<span id="wordCount">0</span>/40 words; empty if unanswerable)</label>
      <textarea id="refAnswer" rows="2"></textarea>
      <label for="notes">Notes (optional)</label>
      <input id="notes">
      <label>Gold Spans (offsets + SHA-256 only; no raw text saved)</label>
      <div id="spansList"></div>
      <div class="row" style="margin-top:12px;">
        <button type="submit">Save &amp; Validate</button>
        <button type="button" id="clearBtn" class="secondary">Clear Form</button>
      </div>
      <div id="statusMsg" class="msg"></div>
    </form>
  </div>
</div>

<div style="padding:0 16px 16px 16px;">
  <div class="card">
    <strong>Saved Entries (evals/dataset/questions.jsonl)</strong>
    <table>
      <thead><tr><th>ID</th><th>Split</th><th>Answerable</th><th>Category</th><th>Spans</th><th>Question</th><th>Actions</th></tr></thead>
      <tbody id="entriesBody"></tbody>
    </table>
  </div>
</div>

<script>
const ANS_CATS = {json.dumps(sorted(ANSWERABLE_CATEGORIES))};
const UNANS_CATS = {json.dumps(sorted(UNANSWERABLE_CATEGORIES))};
let currentSpans = [];
let allEntries = [];

function showMsg(text, isErr) {{
  const el = document.getElementById('statusMsg');
  el.textContent = text;
  el.className = 'msg ' + (isErr ? 'err' : 'ok');
}}

function syncCategories() {{
  const ans = document.getElementById('answerable').value === 'true';
  const sel = document.getElementById('category');
  const prev = sel.value;
  const opts = ans ? ANS_CATS : UNANS_CATS;
  sel.innerHTML = opts.map(c => `<option value="${{c}}">${{c}}</option>`).join('');
  if (opts.includes(prev)) sel.value = prev;
}}

function renderSpans() {{
  const box = document.getElementById('spansList');
  if (!currentSpans.length) {{
    box.innerHTML = '<div style="font-size:12px;color:#6b7280;margin-top:4px;">No spans added yet.</div>';
    return;
  }}
  box.innerHTML = currentSpans.map((s, idx) => {{
    const preview = s.slice_preview
      ? `<pre style="margin:4px 0 0 0;white-space:pre-wrap;font-size:11px;color:#111827;background:#fff;padding:4px;border:1px solid #e5e7eb;border-radius:3px;">${{s.slice_preview.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}}</pre>`
      : '';
    return `
    <div class="span-chip" style="flex-direction:column;align-items:stretch;">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span>g=${{s.group}} | ${{s.doc_id}}[${{s.char_start}}:${{s.char_end}}] | ${{s.text_hash.slice(0,12)}}...</span>
        <button type="button" class="secondary" onclick="removeSpan(${{idx}})">Remove</button>
      </div>
      ${{preview}}
    </div>`;
  }}).join('');
}}

window.removeSpan = function(idx) {{
  currentSpans.splice(idx, 1);
  renderSpans();
}};

function updateCounts(c) {{
  document.getElementById('cTotal').textContent = 'total: ' + c.total;
  document.getElementById('cAns').textContent = 'answerable: ' + c.answerable;
  document.getElementById('cUnans').textContent = 'unanswerable: ' + c.unanswerable;
  document.getElementById('cDev').textContent = 'dev: ' + c.dev;
  document.getElementById('cTest').textContent = 'test: ' + c.test;
}}

async function loadDoc(docId) {{
  const r = await fetch('/api/doc/' + encodeURIComponent(docId));
  const data = await r.json();
  document.getElementById('docText').textContent = data.text || '';
}}

async function loadEntries() {{
  const r = await fetch('/api/entries');
  const data = await r.json();
  allEntries = data.entries;
  updateCounts(data.counts);
  const tbody = document.getElementById('entriesBody');
  tbody.innerHTML = allEntries.map(e => `
    <tr>
      <td>${{e.id}}</td><td>${{e.split}}</td><td>${{e.answerable}}</td><td>${{e.category}}</td>
      <td>${{(e.gold_spans || []).length}}</td><td>${{e.question}}</td>
      <td>
        <button type="button" class="secondary" onclick="editEntry('${{e.id}}')">Edit</button>
        <button type="button" class="danger" onclick="deleteEntry('${{e.id}}')">Delete</button>
      </td>
    </tr>`).join('');
}}

window.editEntry = function(id) {{
  const e = allEntries.find(x => x.id === id);
  if (!e) return;
  document.getElementById('editingId').value = e.id;
  document.getElementById('qid').value = e.id;
  document.getElementById('split').value = e.split;
  document.getElementById('answerable').value = String(e.answerable);
  syncCategories();
  document.getElementById('category').value = e.category;
  document.getElementById('question').value = e.question;
  document.getElementById('refAnswer').value = e.reference_answer || '';
  document.getElementById('notes').value = e.notes || '';
  currentSpans = (e.gold_spans || []).map(s => ({{...s}}));
  renderSpans();
  updateWordCount();
  showMsg('Editing ' + e.id, false);
}};

window.deleteEntry = async function(id) {{
  const r = await fetch('/api/entries/' + encodeURIComponent(id), {{ method: 'DELETE' }});
  const data = await r.json();
  if (!r.ok) return showMsg(data.error || 'Delete failed', true);
  showMsg('Deleted ' + id, false);
  await loadEntries();
}};

function clearForm() {{
  document.getElementById('editingId').value = '';
  document.getElementById('entryForm').reset();
  currentSpans = [];
  syncCategories();
  renderSpans();
  updateWordCount();
}}

function updateWordCount() {{
  const txt = document.getElementById('refAnswer').value.trim();
  document.getElementById('wordCount').textContent = txt ? txt.split(/\\s+/).length : 0;
}}

document.getElementById('refAnswer').addEventListener('input', updateWordCount);
document.getElementById('answerable').addEventListener('change', syncCategories);
document.getElementById('clearBtn').addEventListener('click', clearForm);
document.getElementById('docSelect').addEventListener('change', e => loadDoc(e.target.value));

document.getElementById('addSpanBtn').addEventListener('click', async () => {{
  const sel = window.getSelection().toString();
  if (!sel) return showMsg('Highlight a passage in the document pane first.', true);
  const docId = document.getElementById('docSelect').value;
  const group = parseInt(document.getElementById('spanGroup').value || '0', 10);
  const r = await fetch('/api/span', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ doc_id: docId, span: sel, group }})
  }});
  const data = await r.json();
  if (!r.ok) return showMsg(data.error || 'Span lookup failed', true);
  currentSpans.push(data);
  renderSpans();
  showMsg('Added span from ' + docId, false);
}});

document.getElementById('entryForm').addEventListener('submit', async (ev) => {{
  ev.preventDefault();
  const editingId = document.getElementById('editingId').value;
  const payload = {{
    id: document.getElementById('qid').value.trim(),
    question: document.getElementById('question').value.trim(),
    answerable: document.getElementById('answerable').value === 'true',
    split: document.getElementById('split').value,
    category: document.getElementById('category').value,
    reference_answer: document.getElementById('refAnswer').value.trim(),
    gold_spans: currentSpans.map(({{ doc_id, char_start, char_end, text_hash, group }}) => ({{
      doc_id, char_start, char_end, text_hash, group
    }})),
    notes: document.getElementById('notes').value.trim()
  }};
  const url = editingId ? '/api/entries/' + encodeURIComponent(editingId) : '/api/entries';
  const method = editingId ? 'PUT' : 'POST';
  const r = await fetch(url, {{
    method,
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(payload)
  }});
  const data = await r.json();
  if (!r.ok) return showMsg(data.error || 'Validation failed', true);
  showMsg('Saved and validated ' + payload.id, false);
  clearForm();
  await loadEntries();
}});

(async function init() {{
  syncCategories();
  renderSpans();
  const r = await fetch('/api/docs');
  const data = await r.json();
  document.getElementById('cNorm').textContent = 'normalizer: v' + data.normalizer_version;
  const sel = document.getElementById('docSelect');
  sel.innerHTML = data.documents.map(d =>
    `<option value="${{d.doc_id}}">${{d.doc_id}} (${{d.word_count}}w) — ${{d.title}}</option>`
  ).join('');
  if (data.documents.length) await loadDoc(data.documents[0].doc_id);
  await loadEntries();
}})();
</script>
</body>
</html>
"""


def make_server(
    store: LabelStore,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a localhost-only HTTP server for labeling."""
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"Labeling tool must bind only to localhost/127.0.0.1, got {host!r}")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body = _INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/docs":
                self._send_json(HTTPStatus.OK, store.list_docs())
                return
            if path.startswith("/api/doc/"):
                doc_id = unquote(path[len("/api/doc/") :])
                try:
                    text = store.get_doc_text(doc_id)
                except (FileNotFoundError, ValueError) as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"doc_id": doc_id, "text": text})
                return
            if path == "/api/entries":
                entries = store.read_entries()
                self._send_json(
                    HTTPStatus.OK,
                    {"entries": entries, "counts": store.compute_counts(entries)},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/span":
                try:
                    data = self._read_json()
                    doc_id = str(data.get("doc_id", ""))
                    entry = find_gold_span(
                        doc_id,
                        str(data.get("span", "")),
                        processed_dir=store.processed_dir,
                        group=int(data.get("group", 0)),
                    )
                    doc_text = store.get_doc_text(doc_id)
                    c_start = int(entry["char_start"])
                    c_end = int(entry["char_end"])
                    response_payload = dict(entry)
                    response_payload["slice_preview"] = doc_text[c_start:c_end]
                except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, response_payload)
                return
            if path == "/api/entries":
                try:
                    data = self._read_json()
                    counts = store.upsert_entry(data)
                except (GoldValidationError, ValueError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "counts": counts})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_PUT(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/entries/"):
                original_id = unquote(path[len("/api/entries/") :])
                try:
                    data = self._read_json()
                    counts = store.upsert_entry(data, original_id=original_id)
                except (KeyError, GoldValidationError, ValueError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "counts": counts})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/entries/"):
                entry_id = unquote(path[len("/api/entries/") :])
                try:
                    counts = store.delete_entry(entry_id)
                except (KeyError, GoldValidationError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "counts": counts})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run localhost-only labeling UI for groundtruth-rag.")
    parser.add_argument("--host", default="127.0.0.1", help="Must be 127.0.0.1 or localhost")
    parser.add_argument("--port", type=int, default=8765, help="Local port (default: 8765)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    args = parser.parse_args(argv)

    store = LabelStore(
        dataset_path=args.dataset,
        processed_dir=args.processed_dir,
        manifest_path=args.manifest,
    )
    server = make_server(store, host=args.host, port=args.port)
    print(f"Labeling tool running at http://{args.host}:{args.port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
