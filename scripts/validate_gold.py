"""Validate evals/dataset/*.jsonl gold spans against normalized docs and manifest version."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = ROOT_DIR / "evals" / "dataset"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_MANIFEST_PATH = ROOT_DIR / "data" / "manifest.json"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_SPLITS = frozenset({"dev", "test"})
ANSWERABLE_CATEGORIES = frozenset({
    "single_fact",
    "table_lookup",
    "overlap_dup",
    "ug_vs_grad",
    "multi_passage",
})
UNANSWERABLE_CATEGORIES = frozenset({
    "unanswerable_near_miss",
    "unanswerable_out_of_scope",
})
ALL_CATEGORIES = ANSWERABLE_CATEGORIES | UNANSWERABLE_CATEGORIES
MAX_REFERENCE_ANSWER_WORDS = 40
_PASTE_CHAR_THRESHOLD = 60
_PASTE_WORD_WINDOW = 12
_FORBIDDEN_ROW_KEYS = frozenset({"gold_passage", "passage", "passage_text"})
_FORBIDDEN_SPAN_KEYS = frozenset({"text", "passage", "passage_text"})


class GoldValidationError(ValueError):
    """Raised when any dataset row or gold span fails verification."""


def _sha256_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _collapse_ws_lower(text: str) -> str:
    return " ".join(text.split()).lower()


def _load_verified_doc(
    doc_id: str,
    *,
    ctx: str,
    doc_hashes: dict[str, str],
    processed_dir: Path,
    doc_cache: dict[str, str],
) -> str:
    if doc_id not in doc_hashes:
        raise GoldValidationError(f"{ctx}: doc_id {doc_id!r} not found in manifest")
    if doc_id not in doc_cache:
        doc_path = processed_dir / f"{doc_id}.txt"
        if not doc_path.exists():
            raise GoldValidationError(f"{ctx}: missing normalized file {doc_path}")
        doc_text = doc_path.read_text(encoding="utf-8")
        actual_doc_hash = _sha256_utf8(doc_text)
        expected_doc_hash = doc_hashes[doc_id]
        if actual_doc_hash != expected_doc_hash:
            raise GoldValidationError(
                f"{ctx}: normalized file {doc_path} hash mismatch vs manifest "
                f"(expected {expected_doc_hash}, got {actual_doc_hash})"
            )
        doc_cache[doc_id] = doc_text
    return doc_cache[doc_id]


def _validate_reference_answer(
    reference_answer: object,
    *,
    answerable: bool,
    ctx: str,
    doc_hashes: dict[str, str],
    processed_dir: Path,
    doc_cache: dict[str, str],
    norm_doc_cache: dict[str, str],
) -> None:
    if not isinstance(reference_answer, str):
        raise GoldValidationError(f"{ctx}: 'reference_answer' must be a string")

    if not answerable:
        if reference_answer != "":
            raise GoldValidationError(
                f"{ctx}: unanswerable question must have empty reference_answer"
            )
        return

    if not reference_answer.strip():
        raise GoldValidationError(f"{ctx}: answerable question requires non-empty reference_answer")

    words = reference_answer.split()
    if len(words) > MAX_REFERENCE_ANSWER_WORDS:
        raise GoldValidationError(
            f"{ctx}: reference_answer exceeds {MAX_REFERENCE_ANSWER_WORDS} words (got {len(words)})"
        )

    # Load all corpus docs to guard against pasting a passage verbatim into reference_answer
    for doc_id in doc_hashes:
        if doc_id not in norm_doc_cache:
            doc_path = processed_dir / f"{doc_id}.txt"
            if not doc_path.exists():
                continue
            raw_doc = _load_verified_doc(
                doc_id,
                ctx=ctx,
                doc_hashes=doc_hashes,
                processed_dir=processed_dir,
                doc_cache=doc_cache,
            )
            norm_doc_cache[doc_id] = _collapse_ws_lower(raw_doc)

    ref_norm = _collapse_ws_lower(reference_answer)
    ref_words = ref_norm.split()
    windows = [
        " ".join(ref_words[i : i + _PASTE_WORD_WINDOW])
        for i in range(max(0, len(ref_words) - _PASTE_WORD_WINDOW + 1))
    ]

    for doc_id, doc_norm in norm_doc_cache.items():
        if len(ref_norm) >= _PASTE_CHAR_THRESHOLD and ref_norm in doc_norm:
            raise GoldValidationError(
                f"{ctx}: reference_answer looks like a pasted passage from {doc_id}"
            )
        for window in windows:
            if window in doc_norm:
                raise GoldValidationError(
                    f"{ctx}: reference_answer matches a long ({_PASTE_WORD_WINDOW}+ word) "
                    f"substring of {doc_id}"
                )


def _validate_span_entry(
    span: object,
    *,
    ctx: str,
    doc_hashes: dict[str, str],
    processed_dir: Path,
    doc_cache: dict[str, str],
) -> None:
    if not isinstance(span, dict):
        raise GoldValidationError(f"{ctx}: gold span entry must be a JSON object")

    forbidden = _FORBIDDEN_SPAN_KEYS & set(span.keys())
    if forbidden:
        raise GoldValidationError(f"{ctx}: span must not store raw text keys {sorted(forbidden)}")

    required = {"doc_id", "char_start", "char_end", "text_hash"}
    missing = required - set(span.keys())
    if missing:
        raise GoldValidationError(f"{ctx}: span missing required keys {sorted(missing)}")

    doc_id = span["doc_id"]
    char_start = span["char_start"]
    char_end = span["char_end"]
    text_hash = span["text_hash"]
    group = span.get("group", 0)

    if not isinstance(doc_id, str) or not doc_id:
        raise GoldValidationError(f"{ctx}: invalid doc_id {doc_id!r}")
    if isinstance(char_start, bool) or not isinstance(char_start, int):
        raise GoldValidationError(f"{ctx}: char_start must be an int")
    if isinstance(char_end, bool) or not isinstance(char_end, int):
        raise GoldValidationError(f"{ctx}: char_end must be an int")
    if isinstance(group, bool) or not isinstance(group, int) or group < 0:
        raise GoldValidationError(f"{ctx}: group must be a non-negative int, got {group!r}")
    if not isinstance(text_hash, str) or not _SHA256_RE.match(text_hash):
        raise GoldValidationError(f"{ctx}: text_hash must be a 64-char lowercase hex sha256")

    doc_text = _load_verified_doc(
        doc_id,
        ctx=ctx,
        doc_hashes=doc_hashes,
        processed_dir=processed_dir,
        doc_cache=doc_cache,
    )
    if char_start < 0 or char_end <= char_start or char_end > len(doc_text):
        raise GoldValidationError(
            f"{ctx}: invalid offset range [{char_start}, {char_end}) for {doc_id} (len={len(doc_text)})"
        )

    actual_span_hash = _sha256_utf8(doc_text[char_start:char_end])
    if actual_span_hash != text_hash:
        raise GoldValidationError(
            f"{ctx}: span hash mismatch in {doc_id}[{char_start}:{char_end}] "
            f"(expected {text_hash}, got {actual_span_hash})"
        )


def validate_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> tuple[int, int, str]:
    """Validate all JSONL files in dataset_dir; returns (row_count, span_count, normalizer_version)."""
    if not manifest_path.exists():
        raise GoldValidationError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_version = manifest.get("normalizer_version")
    if not isinstance(manifest_version, str) or not manifest_version:
        raise GoldValidationError("Manifest missing valid normalizer_version")

    doc_hashes: dict[str, str] = {}
    for doc in manifest.get("documents", []):
        doc_id = doc.get("doc_id")
        norm_hash = doc.get("sha256_normalized")
        if isinstance(doc_id, str) and isinstance(norm_hash, str):
            doc_hashes[doc_id] = norm_hash

    if not dataset_dir.exists():
        raise GoldValidationError(f"Dataset directory not found: {dataset_dir}")

    jsonl_files = sorted(dataset_dir.glob("*.jsonl"))
    seen_ids: set[str] = set()
    doc_cache: dict[str, str] = {}
    norm_doc_cache: dict[str, str] = {}
    row_count = 0
    span_count = 0

    for jsonl_path in jsonl_files:
        raw_content = jsonl_path.read_text(encoding="utf-8")
        if not raw_content:
            continue
        for line_num, line in enumerate(raw_content.splitlines(), start=1):
            ctx = f"{jsonl_path.name}:{line_num}"
            if not line.strip():
                raise GoldValidationError(f"{ctx}: blank line in JSONL file")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GoldValidationError(f"{ctx}: invalid JSON ({exc})") from exc

            if not isinstance(row, dict):
                raise GoldValidationError(f"{ctx}: row must be a JSON object")

            forbidden_row = _FORBIDDEN_ROW_KEYS & set(row.keys())
            if forbidden_row:
                raise GoldValidationError(
                    f"{ctx}: row must not store raw passage text keys {sorted(forbidden_row)}"
                )

            qid = row.get("id")
            if not isinstance(qid, str) or not qid.strip():
                raise GoldValidationError(f"{ctx}: missing or empty 'id'")
            if qid in seen_ids:
                raise GoldValidationError(f"{ctx}: duplicate question id {qid!r}")
            seen_ids.add(qid)
            ctx = f"{ctx} ({qid})"

            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                raise GoldValidationError(f"{ctx}: missing or empty 'question'")

            answerable = row.get("answerable")
            if not isinstance(answerable, bool):
                raise GoldValidationError(f"{ctx}: 'answerable' must be a boolean")

            category = row.get("category")
            if category not in ALL_CATEGORIES:
                raise GoldValidationError(
                    f"{ctx}: invalid 'category' {category!r}; expected one of {sorted(ALL_CATEGORIES)}"
                )
            if answerable and category not in ANSWERABLE_CATEGORIES:
                raise GoldValidationError(
                    f"{ctx}: category {category!r} requires answerable=false"
                )
            if not answerable and category not in UNANSWERABLE_CATEGORIES:
                raise GoldValidationError(
                    f"{ctx}: category {category!r} requires answerable=true"
                )

            if "reference_answer" not in row:
                raise GoldValidationError(f"{ctx}: missing required 'reference_answer'")
            _validate_reference_answer(
                row["reference_answer"],
                answerable=answerable,
                ctx=ctx,
                doc_hashes=doc_hashes,
                processed_dir=processed_dir,
                doc_cache=doc_cache,
                norm_doc_cache=norm_doc_cache,
            )

            split = row.get("split")
            if split not in _VALID_SPLITS:
                raise GoldValidationError(f"{ctx}: 'split' must be 'dev' or 'test', got {split!r}")

            row_norm_ver = row.get("normalizer_version")
            if row_norm_ver != manifest_version:
                raise GoldValidationError(
                    f"{ctx}: normalizer_version mismatch (row={row_norm_ver!r}, manifest={manifest_version!r})"
                )

            notes = row.get("notes", "")
            if not isinstance(notes, str):
                raise GoldValidationError(f"{ctx}: 'notes' must be a string")

            gold_spans = row.get("gold_spans")
            if not isinstance(gold_spans, list):
                raise GoldValidationError(f"{ctx}: 'gold_spans' must be a list")

            if answerable and len(gold_spans) == 0:
                raise GoldValidationError(f"{ctx}: answerable question must have at least one gold span")
            if not answerable and len(gold_spans) != 0:
                raise GoldValidationError(f"{ctx}: unanswerable question must have empty gold_spans")

            for idx, span in enumerate(gold_spans):
                _validate_span_entry(
                    span,
                    ctx=f"{ctx} span[{idx}]",
                    doc_hashes=doc_hashes,
                    processed_dir=processed_dir,
                    doc_cache=doc_cache,
                )
                span_count += 1

            row_count += 1

    return row_count, span_count, manifest_version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate evals/dataset/*.jsonl against normalized docs and manifest normalizer_version."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    args = parser.parse_args(argv)

    try:
        rows, spans, version = validate_dataset(
            dataset_dir=args.dataset_dir,
            processed_dir=args.processed_dir,
            manifest_path=args.manifest,
        )
    except GoldValidationError as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    print(f"Validated {rows} rows ({spans} gold spans) against normalizer v{version}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
