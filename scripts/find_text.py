"""Search normalized docs and print a short exact slice around each hit."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_MANIFEST_PATH = ROOT_DIR / "data" / "manifest.json"
_CONTEXT_EACH_SIDE = 100


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def _load_doc_ids(manifest_path: Path) -> list[str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Manifest is not valid JSON: {manifest_path}") from exc
    documents = manifest.get("documents")
    if not isinstance(documents, list):
        raise TypeError("Manifest is missing a documents list")
    doc_ids: list[str] = []
    for doc in documents:
        if not isinstance(doc, dict):
            raise TypeError("Manifest document entry must be an object")
        doc_id = doc.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"Manifest document is missing doc_id: {doc!r}")
        if "/" in doc_id or "\\" in doc_id or ".." in doc_id:
            raise ValueError(f"Invalid doc_id: {doc_id!r}")
        doc_ids.append(doc_id)
    return doc_ids


def _window(text: str, start: int, end: int) -> str:
    """Return about 100 characters on each side of text[start:end], on word boundaries."""
    left = max(0, start - _CONTEXT_EACH_SIDE)
    right = min(len(text), end + _CONTEXT_EACH_SIDE)
    if left > 0:
        snapped = max(text.rfind(" ", 0, left + 1), text.rfind("\n", 0, left + 1))
        if snapped != -1 and start - snapped <= _CONTEXT_EACH_SIDE + 40:
            left = snapped + 1
    if right < len(text):
        snapped = max(text.rfind(" ", end, right), text.rfind("\n", end, right))
        if snapped > end:
            right = snapped
    return text[left:right].strip("\n")


def find_matches(term: str, processed_dir: Path, manifest_path: Path) -> list[tuple[str, str]]:
    """Return (doc_id, exact snippet) for every literal case-insensitive hit, in manifest order."""
    if not term.strip():
        raise ValueError("Search term must not be empty")
    pattern = re.compile(re.escape(term), re.IGNORECASE)
    matches: list[tuple[str, str]] = []
    for doc_id in _load_doc_ids(manifest_path):
        doc_path = processed_dir / f"{doc_id}.txt"
        if not doc_path.is_file():
            raise FileNotFoundError(f"Normalized document not found for {doc_id}: {doc_path}")
        text = doc_path.read_text(encoding="utf-8")
        matches.extend(
            (doc_id, _window(text, match.start(), match.end())) for match in pattern.finditer(text)
        )
    return matches


def format_matches(matches: list[tuple[str, str]]) -> str:
    blocks = [f"{doc_id}\n{snippet}" for doc_id, snippet in matches]
    noun = "match" if len(matches) == 1 else "matches"
    blocks.append(f"{len(matches)} {noun}")
    return "\n\n".join(blocks) + "\n"


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Find a literal phrase in normalized docs and print the doc_id plus nearby text."
    )
    parser.add_argument("term", nargs="+", help="Literal text to find. Matching ignores case.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    args = parser.parse_args(argv)
    term = " ".join(args.term)
    try:
        matches = find_matches(term, args.processed_dir, args.manifest)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not matches:
        print(f"No matches for {term!r}.", file=sys.stderr)
        return 1
    print(format_matches(matches), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
