"""Normalize raw HTML/PDF documents into data/processed/ and build data/manifest.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ingestion.normalize import (
    NORMALIZER_VERSION,
    normalize_html,
    normalize_pdf,
    sha256_text,
)

SOURCES_PATH = ROOT_DIR / "data" / "sources.json"
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MANIFEST_PATH = ROOT_DIR / "data" / "manifest.json"


def main() -> int:
    sources_cfg = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    documents: list[dict[str, object]] = []
    warnings_count = 0

    for src in sources_cfg["sources"]:
        doc_id = src["doc_id"]
        meta_path = RAW_DIR / f"{doc_id}.meta.json"
        if not meta_path.exists():
            print(f"MISSING raw metadata for {doc_id}; skipping")
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_path = RAW_DIR / meta["raw_filename"]
        ext = raw_path.suffix.lower()

        doc_warnings: list[str] = []
        if ext == ".pdf":
            norm_text, doc_warnings = normalize_pdf(raw_path)
            # Run a second pass to verify byte-identical determinism
            norm_text_2, _ = normalize_pdf(raw_path)
        else:
            raw_html = raw_path.read_text(encoding="utf-8", errors="replace")
            norm_text = normalize_html(raw_html)
            norm_text_2 = normalize_html(raw_html)

        if norm_text != norm_text_2:
            raise RuntimeError(f"Non-deterministic normalization detected for {doc_id}")

        out_path = PROCESSED_DIR / f"{doc_id}.txt"
        out_path.write_bytes(norm_text.encode("utf-8"))

        norm_hash = sha256_text(norm_text)
        word_count = len(norm_text.split())
        char_count = len(norm_text)
        if word_count < 30:
            doc_warnings.append(f"very short normalized text ({word_count} words)")
        if doc_warnings:
            warnings_count += len(doc_warnings)

        title = meta.get("extracted_title") or doc_id
        documents.append({
            "doc_id": doc_id,
            "url": meta["source_url"],
            "final_url": meta["final_url"],
            "title": title,
            "source_group": meta["source_group"],
            "academic_year": meta["academic_year"],
            "overlap_topic": meta.get("overlap_topic"),
            "fetch_date": meta["fetched_at"],
            "content_type": meta["content_type"],
            "sha256_raw": meta["sha256_raw"],
            "sha256_normalized": norm_hash,
            "normalizer_version": NORMALIZER_VERSION,
            "word_count": word_count,
            "char_count": char_count,
            "license_note": meta["license_note"],
            "copyright_notice": meta["copyright_notice"],
            "warnings": doc_warnings,
        })

    manifest = {
        "corpus_name": sources_cfg["corpus_name"],
        "pinned_academic_year": sources_cfg["pinned_academic_year"],
        "normalizer_version": NORMALIZER_VERSION,
        "document_count": len(documents),
        "total_words": sum(int(d["word_count"]) for d in documents),
        "documents": documents,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Normalized {len(documents)} documents "
        f"(total_words={manifest['total_words']}, warnings={warnings_count})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
