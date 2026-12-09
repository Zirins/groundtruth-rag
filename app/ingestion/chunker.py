"""Hand-rolled configurable chunkers preserving exact char_start/char_end offsets."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import PipelineConfig

_HEADING_LINE_RE = re.compile(r"(?m)^#{1,6}\s+.+$")


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of a normalized document with exact character offsets."""

    doc_id: str
    ordinal: int
    char_start: int
    char_end: int
    text: str


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim leading and trailing whitespace while keeping exact offsets into text."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def chunk_fixed(
    doc_id: str,
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    base_offset: int = 0,
    start_ordinal: int = 0,
) -> list[Chunk]:
    """Fixed-size character chunker with overlap and word-boundary snapping."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    n = len(text)
    if n == 0:
        return []

    chunks: list[Chunk] = []
    pos = 0
    ordinal = start_ordinal

    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            break

        raw_end = min(pos + chunk_size, n)
        end = raw_end
        if raw_end < n and not text[raw_end].isspace():
            min_snap = pos + int(chunk_size * 0.8)
            snap = text.rfind(" ", min_snap, raw_end)
            nl_snap = text.rfind("\n", min_snap, raw_end)
            best_snap = max(snap, nl_snap)
            if best_snap > pos:
                end = best_snap

        t_start, t_end = _trim_span(text, pos, end)
        if t_end > t_start:
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    ordinal=ordinal,
                    char_start=base_offset + t_start,
                    char_end=base_offset + t_end,
                    text=text[t_start:t_end],
                )
            )
            ordinal += 1

        if end >= n:
            break

        next_pos = end - chunk_overlap
        if next_pos <= pos:
            next_pos = pos + 1
        pos = next_pos

    return chunks


def _is_orphan_heading(text: str, start: int, end: int) -> bool:
    """True when a section is only a markdown heading and the whitespace after it."""
    line_end = text.find("\n", start, end)
    if line_end == -1:
        heading_line = text[start:end]
        body = ""
    else:
        heading_line = text[start:line_end]
        body = text[line_end + 1 : end]
    if _HEADING_LINE_RE.fullmatch(heading_line) is None:
        return False
    return body.strip() == ""


def _merge_orphan_headings(text: str, sections: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Attach a heading that has no body to the following section."""
    merged: list[tuple[int, int]] = []
    index = 0
    while index < len(sections):
        start, end = sections[index]
        if _is_orphan_heading(text, start, end) and index + 1 < len(sections):
            _next_start, next_end = sections[index + 1]
            sections[index + 1] = (start, next_end)
            index += 1
            continue
        merged.append((start, end))
        index += 1
    return merged


def chunk_heading(
    doc_id: str,
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Heading-aware chunker: split on markdown headings, then size-cap long sections.

    A heading with no body of its own is kept on the following section so it is
    not stored as a tiny chunk. Sections longer than chunk_size are split with
    the fixed-size chunker, so the heading stays on the first piece.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    n = len(text)
    if n == 0:
        return []

    boundaries = [m.start() for m in _HEADING_LINE_RE.finditer(text)]
    if not boundaries:
        return chunk_fixed(doc_id, text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    sections: list[tuple[int, int]] = []
    if boundaries[0] > 0:
        sections.append((0, boundaries[0]))
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else n
        sections.append((start, end))
    sections = _merge_orphan_headings(text, sections)

    chunks: list[Chunk] = []
    ordinal = 0
    for sec_start, sec_end in sections:
        t_start, t_end = _trim_span(text, sec_start, sec_end)
        if t_end <= t_start:
            continue
        sec_text = text[t_start:t_end]
        if len(sec_text) <= chunk_size:
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    ordinal=ordinal,
                    char_start=t_start,
                    char_end=t_end,
                    text=sec_text,
                )
            )
            ordinal += 1
        else:
            sub_chunks = chunk_fixed(
                doc_id,
                sec_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                base_offset=t_start,
                start_ordinal=ordinal,
            )
            chunks.extend(sub_chunks)
            ordinal += len(sub_chunks)

    return chunks


def chunk_document(doc_id: str, text: str, config: PipelineConfig) -> list[Chunk]:
    """Dispatch to the configured chunker using PipelineConfig parameters."""
    if config.chunker == "fixed":
        return chunk_fixed(
            doc_id,
            text,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    if config.chunker == "heading":
        return chunk_heading(
            doc_id,
            text,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    raise ValueError(f"Unsupported chunker: {config.chunker!r}")
