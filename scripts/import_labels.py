"""Import a markdown labeling inbox into questions.jsonl gold spans."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.make_gold_span import find_gold_span
from scripts.validate_gold import GoldValidationError, validate_dataset

DEFAULT_INBOX_PATH = ROOT_DIR / "evals" / "dataset" / "labeling_inbox.md"
DEFAULT_DATASET_PATH = ROOT_DIR / "evals" / "dataset" / "questions.jsonl"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_MANIFEST_PATH = ROOT_DIR / "data" / "manifest.json"

_QUESTION_FIELDS = frozenset({
    "id",
    "split",
    "category",
    "question",
    "answerable",
    "reference_answer",
    "notes",
})
_REQUIRED_FIELDS = (
    "id",
    "split",
    "category",
    "question",
    "answerable",
    "reference_answer",
)


class ImportLabelsError(ValueError):
    """Raised when an inbox block cannot be turned into a gold row."""


@dataclass
class _Passage:
    doc_id: str
    group: int
    text: str
    line_no: int


@dataclass
class _Block:
    line_no: int
    fields: dict[str, str] = field(default_factory=dict)
    passages: list[_Passage] = field(default_factory=list)


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def _is_placeholder(value: str) -> bool:
    stripped = value.strip()
    return len(stripped) >= 3 and stripped.startswith("<") and stripped.endswith(">")


def _parse_inbox(text: str) -> list[_Block]:
    questions: list[_Block] = []
    current: _Block | None = None
    doc_id: str | None = None
    group = 0
    saw_passage = False
    in_passage = False
    passage_lines: list[str] = []
    passage_line_no = 0

    def start_block(line_no: int) -> None:
        nonlocal current, doc_id, group, saw_passage
        current = _Block(line_no=line_no)
        doc_id = None
        group = 0
        saw_passage = False

    def finish_block() -> None:
        nonlocal current
        if current is None:
            return
        if current.fields or current.passages:
            questions.append(current)
        current = None

    def add_passage(passage: str, line_no: int) -> None:
        nonlocal saw_passage
        if current is None:
            raise ImportLabelsError(f"line {line_no}: PASSAGE is outside a question block")
        if not passage.strip():
            raise ImportLabelsError(f"line {line_no}: PASSAGE is empty")
        if _is_placeholder(passage):
            raise ImportLabelsError(f"line {line_no}: replace placeholder text before importing")
        if doc_id is None:
            raise ImportLabelsError(f"line {line_no}: PASSAGE needs a doc_id above it")
        current.passages.append(
            _Passage(doc_id=doc_id, group=group, text=passage, line_no=line_no)
        )
        saw_passage = True

    for line_no, line in enumerate(text.lstrip("\ufeff").splitlines(), start=1):
        if in_passage:
            if line.strip() == "END PASSAGE":
                add_passage("\n".join(passage_lines), passage_line_no)
                in_passage = False
                passage_lines = []
            else:
                passage_lines.append(line)
            continue

        if line.strip() == "---":
            finish_block()
            start_block(line_no)
            continue
        if current is None or not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.strip() == "OR":
            if not saw_passage:
                raise ImportLabelsError(f"line {line_no}: OR must come after a PASSAGE")
            group += 1
            saw_passage = False
            continue
        if line.lstrip().startswith("PASSAGE:"):
            rest = line.lstrip()[len("PASSAGE:") :].removeprefix(" ")
            if rest == "":
                in_passage = True
                passage_lines = []
                passage_line_no = line_no
            else:
                add_passage(rest, line_no)
            continue

        key, separator, value = line.partition(":")
        if separator != ":" or key.strip() not in _QUESTION_FIELDS | {"doc_id"}:
            shown = line if len(line) <= 80 else line[:80] + "..."
            raise ImportLabelsError(f"line {line_no}: unexpected line {shown!r}")
        key = key.strip()
        value = value.removeprefix(" ")
        if _is_placeholder(value):
            raise ImportLabelsError(f"line {line_no}: replace placeholder text before importing")
        if key == "doc_id":
            cleaned = value.strip()
            if not cleaned:
                raise ImportLabelsError(f"line {line_no}: doc_id is empty")
            doc_id = cleaned
            continue
        if key in current.fields:
            raise ImportLabelsError(f"line {line_no}: duplicate field {key!r}")
        current.fields[key] = value

    if in_passage:
        raise ImportLabelsError(f"line {passage_line_no}: PASSAGE is missing its END PASSAGE line")
    finish_block()
    if not questions:
        raise ImportLabelsError(
            "No question blocks found. Start each question with a line that is exactly ---."
        )
    return questions


def _rows_from_blocks(
    blocks: list[_Block],
    processed_dir: Path,
    normalizer_version: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for block in blocks:
        missing = [name for name in _REQUIRED_FIELDS if name not in block.fields]
        if missing:
            raise ImportLabelsError(f"line {block.line_no}: missing {missing[0]}")
        question_id = block.fields["id"].strip()
        if not question_id:
            raise ImportLabelsError(f"line {block.line_no}: id is empty")
        answerable_text = block.fields["answerable"].strip().lower()
        if answerable_text == "yes":
            answerable = True
        elif answerable_text == "no":
            answerable = False
        else:
            raise ImportLabelsError(
                f"{question_id}: answerable must be yes or no, got {block.fields['answerable']!r}"
            )

        spans: list[dict[str, object]] = []
        for number, passage in enumerate(block.passages, start=1):
            label = f"{question_id} passage {number} (line {passage.line_no})"
            try:
                span = find_gold_span(
                    passage.doc_id,
                    passage.text,
                    processed_dir=processed_dir,
                    group=passage.group,
                )
            except FileNotFoundError as exc:
                raise ImportLabelsError(f"{label}: {exc}") from exc
            except ValueError as exc:
                message = str(exc)
                if "not found" in message.lower():
                    message += ". Copy the quote exactly from that file, including line breaks"
                preview = " ".join(passage.text.split())
                if len(preview) > 60:
                    preview = preview[:60] + "..."
                raise ImportLabelsError(f"{label}: {message}. Quote starts with {preview!r}") from exc
            spans.append(span)

        rows.append({
            "id": question_id,
            "question": block.fields["question"].strip(),
            "answerable": answerable,
            "split": block.fields["split"].strip(),
            "category": block.fields["category"].strip(),
            "reference_answer": block.fields["reference_answer"].strip(),
            "normalizer_version": normalizer_version,
            "gold_spans": spans,
            "notes": block.fields.get("notes", "").strip(),
        })
    return rows


def _read_normalizer_version(manifest_path: Path) -> str:
    if not manifest_path.is_file():
        raise ImportLabelsError(f"Manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ImportLabelsError(f"Manifest is not valid JSON: {manifest_path}") from exc
    version = manifest.get("normalizer_version")
    if not isinstance(version, str) or not version:
        raise ImportLabelsError("Manifest is missing normalizer_version")
    return version


def _validate_text(
    dataset_path: Path,
    text: str,
    processed_dir: Path,
    manifest_path: Path,
    *,
    include_siblings: bool,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        if include_siblings and dataset_path.parent.is_dir():
            for other in dataset_path.parent.glob("*.jsonl"):
                if other.name != dataset_path.name:
                    (dest / other.name).write_bytes(other.read_bytes())
        (dest / dataset_path.name).write_text(text, encoding="utf-8", newline="\n")
        try:
            validate_dataset(dest, processed_dir, manifest_path)
        except GoldValidationError as exc:
            raise ImportLabelsError(str(exc)) from exc


def _merged_text(dataset_path: Path, rows: list[dict[str, object]]) -> str:
    existing = dataset_path.read_text(encoding="utf-8") if dataset_path.exists() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    added = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return existing + added


def load_questions(
    inbox_path: Path,
    processed_dir: Path,
    manifest_path: Path,
    dataset_path: Path,
) -> list[dict[str, object]]:
    """Parse the inbox, resolve PASSAGE quotes to gold spans, and validate without writing."""
    if not inbox_path.is_file():
        raise ImportLabelsError(
            f"Inbox not found: {inbox_path}. "
            "Copy evals/dataset/labeling_inbox.template.md to evals/dataset/labeling_inbox.md and fill it in."
        )
    blocks = _parse_inbox(inbox_path.read_text(encoding="utf-8"))
    version = _read_normalizer_version(manifest_path)
    rows = _rows_from_blocks(blocks, processed_dir, version)
    new_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    _validate_text(
        dataset_path,
        new_text,
        processed_dir,
        manifest_path,
        include_siblings=False,
    )
    merged = _merged_text(dataset_path, rows)
    if merged != new_text:
        _validate_text(
            dataset_path,
            merged,
            processed_dir,
            manifest_path,
            include_siblings=True,
        )
    return rows


def _summary(rows: list[dict[str, object]], *, wrote: bool, dataset_path: Path) -> str:
    mode = "WROTE" if wrote else "DRY RUN"
    lines = [f"{mode}: {len(rows)} question(s)."]
    for row in rows:
        spans = row["gold_spans"]
        assert isinstance(spans, list)
        groups = sorted({int(span["group"]) for span in spans})
        lines.append(
            f"{row['id']} {row['category']} {row['split']} "
            f"answerable={row['answerable']} spans={len(spans)} groups={groups}"
        )
    if wrote:
        lines.append(f"Appended to {dataset_path}.")
    else:
        lines.append("No file written. Re-run with --write to append.")
    return "\n".join(lines) + "\n"


def _write_dataset(dataset_path: Path, text: str) -> None:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=dataset_path.parent,
        prefix=f".{dataset_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(dataset_path)


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    parser = argparse.ArgumentParser(
        description=(
            "Turn labeling_inbox.md PASSAGE quotes into gold spans. "
            "Dry-run unless --write is set."
        )
    )
    parser.add_argument("--inbox", type=Path, default=DEFAULT_INBOX_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Append validated rows to the dataset JSONL. Omit this for a dry run.",
    )
    args = parser.parse_args(argv)
    try:
        rows = load_questions(args.inbox, args.processed_dir, args.manifest, args.dataset)
        if args.write:
            _write_dataset(args.dataset, _merged_text(args.dataset, rows))
    except ImportLabelsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(_summary(rows, wrote=args.write, dataset_path=args.dataset), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
