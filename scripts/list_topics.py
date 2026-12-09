"""Print each corpus doc_id and the headings in its normalized text."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_MANIFEST_PATH = ROOT_DIR / "data" / "manifest.json"

_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+\S")
_SECTION_HEADING_RE = re.compile(r"^(?:[IVX]+|[A-Z])\. [A-Z]")
_ENDS_PUNCT_RE = re.compile(r"[.,;?!:]$")


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def _markdown_headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if _MARKDOWN_HEADING_RE.match(line)]


def _is_plain_heading(line: str) -> bool:
    letters = [char for char in line if char.isalpha()]
    if len(letters) < 3:
        return False
    if len(line) <= 100 and all(char.isupper() for char in letters) and not line.endswith("."):
        return True
    if _SECTION_HEADING_RE.match(line) and len(line) <= 120:
        return True
    words = line.split()
    titled = sum(1 for word in words if word[:1].isupper())
    return (
        len(line) <= 65
        and bool(line[:1].isupper())
        and not _ENDS_PUNCT_RE.search(line)
        and 1 <= len(words) <= 8
        and titled >= max(1, (len(words) + 1) // 2)
    )


def _plain_headings(text: str) -> list[str]:
    lines = text.splitlines()
    headings: list[str] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        prev_blank = index == 0 or lines[index - 1] == ""
        next_blank = index == len(lines) - 1 or lines[index + 1] == ""
        if prev_blank and next_blank and _is_plain_heading(line):
            headings.append(line)
    return headings


def headings_for_document(text: str) -> list[str]:
    """Markdown headings when the normalizer wrote them, otherwise plain section lines."""
    markdown = _markdown_headings(text)
    if markdown:
        return markdown
    return _plain_headings(text)


def format_topics(processed_dir: Path, manifest_path: Path) -> str:
    """Return one block per manifest document, in manifest order."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Manifest is not valid JSON: {manifest_path}") from exc

    documents = manifest.get("documents")
    if not isinstance(documents, list):
        raise TypeError("Manifest is missing a documents list")

    blocks: list[str] = []
    for doc in documents:
        if not isinstance(doc, dict):
            raise TypeError("Manifest document entry must be an object")
        doc_id = doc.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"Manifest document is missing doc_id: {doc!r}")
        if "/" in doc_id or "\\" in doc_id or ".." in doc_id:
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        doc_path = processed_dir / f"{doc_id}.txt"
        if not doc_path.is_file():
            raise FileNotFoundError(f"Normalized document not found for {doc_id}: {doc_path}")
        headings = headings_for_document(doc_path.read_text(encoding="utf-8"))
        lines = [doc_id]
        if headings:
            lines.extend(f"  {heading}" for heading in headings)
        else:
            lines.append("  (no headings)")
        blocks.append("\n".join(lines))

    body = "\n\n".join(blocks)
    if body:
        body += "\n\n"
    return f"{body}{len(documents)} documents\n"


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Print each doc_id and the headings in its normalized text."
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    args = parser.parse_args(argv)
    try:
        report = format_topics(args.processed_dir, args.manifest)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
