"""Compute a deterministic (doc_id, char_start, char_end, text_hash, group) gold span entry."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def find_gold_span(
    doc_id: str,
    span: str,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    group: int = 0,
) -> dict[str, object]:
    """Locate an unambiguous span in normalized text and return its offset+hash dict."""
    if not doc_id or "/" in doc_id or "\\" in doc_id:
        raise ValueError(f"Invalid doc_id: {doc_id!r}")
    if isinstance(group, bool) or not isinstance(group, int) or group < 0:
        raise ValueError(f"group must be a non-negative integer, got {group!r}")

    normalized_span = span.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized_span:
        raise ValueError("Span must not be empty")

    doc_path = processed_dir / f"{doc_id}.txt"
    if not doc_path.exists():
        raise FileNotFoundError(f"Normalized document not found: {doc_path}")

    doc_text = doc_path.read_text(encoding="utf-8")
    offsets: list[int] = []
    pos = 0
    while True:
        idx = doc_text.find(normalized_span, pos)
        if idx == -1:
            break
        offsets.append(idx)
        pos = idx + 1

    if not offsets:
        raise ValueError(f"Span not found in {doc_path}")
    if len(offsets) > 1:
        raise ValueError(
            f"Ambiguous span: found {len(offsets)} occurrences in {doc_path} "
            f"at char offsets {offsets}; provide a longer unique span"
        )

    char_start = offsets[0]
    char_end = char_start + len(normalized_span)
    matched = doc_text[char_start:char_end]
    text_hash = hashlib.sha256(matched.encode("utf-8")).hexdigest()
    return {
        "doc_id": doc_id,
        "char_start": char_start,
        "char_end": char_end,
        "text_hash": text_hash,
        "group": group,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Find char_start/char_end and SHA-256 for a span in data/processed/<doc_id>.txt."
    )
    parser.add_argument("--doc-id", required=True, help="Document ID (without .txt)")
    parser.add_argument("--span", default=None, help="Exact text span copied from data/processed/<doc_id>.txt")
    parser.add_argument("--span-file", type=Path, default=None, help="Optional UTF-8 file containing the span")
    parser.add_argument(
        "--group",
        type=int,
        default=0,
        help="Span group index (default: 0; same group = AND, different groups = OR)",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory holding normalized <doc_id>.txt files",
    )
    args = parser.parse_args(argv)

    if args.span is not None and args.span_file is not None:
        print("Error: pass either --span or --span-file, not both", file=sys.stderr)
        return 1

    if args.span is not None:
        span_text = args.span
    elif args.span_file is not None:
        span_text = args.span_file.read_text(encoding="utf-8")
    else:
        span_text = sys.stdin.read()

    try:
        entry = find_gold_span(
            args.doc_id,
            span_text,
            processed_dir=args.processed_dir,
            group=args.group,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(entry))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
