"""Deterministic raw HTML/PDF -> clean UTF-8 text normalizer."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

NORMALIZER_VERSION = "1.0.1"

_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "footer", "nav", "aside", "form", "button"})
_VOID_TAGS = frozenset({
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
})
_SKIP_CLASS_TOKENS = frozenset({
    "breadcrumb",
    "pdf-link",
    "wpi-contact",
    "block-contact-social",
    "skip-link",
    "visually-hidden",
    "toolbar",
    "cookie",
})
_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_BLOCK_TAGS = frozenset({"p", "div", "section", "article", "blockquote", "pre", "ul", "ol", "dl", "dt", "dd"})

_PAGE_NUM_RE = re.compile(
    r"^(?:page\s+\d+(?:\s+of\s+\d+)?|[-–—]?\s*\d{1,3}\s*[-–—]?)$",
    re.IGNORECASE,
)
_TOC_DOT_LEADER_RE = re.compile(r"\.{4,}\s*\d*\s*$")
_LIST_START_RE = re.compile(r"^(?:[•\-*]\s+|\d{1,2}\.\s+|[ivx]{1,5}\.\s+|\([a-z0-9]{1,4}\)\s+)")
_SECTION_HEADING_RE = re.compile(r"^(?:[IVX]+|[A-Z])\.\s+[A-Z]")
_SENTENCE_END_RE = re.compile(r"[.!?][\"”’\)]*$")


def _should_skip_attrs(tag: str, attrs: dict[str, str], *, allow_button: bool = False) -> bool:
    if tag in _SKIP_TAGS:
        return not (allow_button and tag == "button")
    role = (attrs.get("role") or "").lower()
    aria_label = (attrs.get("aria-label") or "").lower()
    if role == "navigation" or "breadcrumb" in aria_label:
        return True
    classes = set((attrs.get("class") or "").lower().split())
    return bool(classes & _SKIP_CLASS_TOKENS)


class _MainHtmlExtractor(HTMLParser):
    """Extract clean structured text from the <main> (or body) region of an HTML page."""

    def __init__(self, has_main: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.has_main = has_main
        self.in_main = not has_main
        self.main_depth = 0
        self.skip_stack: list[str] = []
        self.tokens: list[str] = []
        self.heading_level: int | None = None
        self.heading_buf: list[str] = []
        self.in_table = False
        self.row_cells: list[str] = []
        self.in_cell = False
        self.cell_buf: list[str] = []
        self.degree_row_stack: list[dict[str, object]] = []

    def _active_degree_cell(self) -> dict[str, object] | None:
        for frame in reversed(self.degree_row_stack):
            if frame["in_cell"]:
                return frame
        return None

    def _emit(self, text: str) -> None:
        active_cell = self._active_degree_cell()
        if active_cell is not None:
            active_cell["cell_buf"].append(text)  # type: ignore[union-attr]
        elif self.heading_level is not None:
            self.heading_buf.append(text)
        elif self.in_cell:
            self.cell_buf.append(text)
        else:
            self.tokens.append(text)

    def _flush_degree_cells(self, frame: dict[str, object]) -> None:
        cells = [c for c in frame["cells"] if c]  # type: ignore[union-attr]
        if cells:
            self.tokens.append(" | ".join(cells) + "\n")
        frame["cells"] = []

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs = {k.lower(): (v or "") for k, v in attrs_list}
        classes = set((attrs.get("class") or "").lower().split())

        if self.has_main and not self.in_main:
            if tag == "main":
                self.in_main = True
                self.main_depth = 1
            return

        if self.has_main and self.in_main and tag == "main":
            self.main_depth += 1

        if self.skip_stack:
            if tag not in _VOID_TAGS:
                self.skip_stack.append(tag)
            return

        allow_button = self._active_degree_cell() is not None
        if _should_skip_attrs(tag, attrs, allow_button=allow_button):
            if tag not in _VOID_TAGS:
                self.skip_stack.append(tag)
            return

        if "degree-row" in classes:
            self.degree_row_stack.append({
                "depth": 1,
                "cells": [],
                "in_cell": False,
                "cell_depth": 0,
                "cell_buf": [],
            })
            return

        if self.degree_row_stack:
            top = self.degree_row_stack[-1]
            if tag not in _VOID_TAGS:
                top["depth"] = int(top["depth"]) + 1
            if top["in_cell"]:
                if tag not in _VOID_TAGS:
                    top["cell_depth"] = int(top["cell_depth"]) + 1
                return
            if int(top["depth"]) == 2 and any(c.startswith("col-") for c in classes):
                top["in_cell"] = True
                top["cell_depth"] = 1
                top["cell_buf"] = []
                return
            if "elective-group-details" in classes:
                self._flush_degree_cells(top)

        if tag in _HEADING_TAGS:
            self._emit("\n\n")
            self.heading_level = _HEADING_TAGS[tag]
            self.heading_buf = []
        elif tag == "br":
            self._emit("\n")
        elif tag == "li":
            self._emit("\n- ")
        elif tag == "table":
            self.in_table = True
            self._emit("\n\n")
        elif tag == "tr" and self.in_table:
            self.row_cells = []
        elif tag in ("th", "td") and self.in_table:
            self.in_cell = True
            self.cell_buf = []
        elif tag in _BLOCK_TAGS:
            self._emit("\n\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.has_main and not self.in_main:
            return

        if self.skip_stack:
            if tag in self.skip_stack:
                while self.skip_stack:
                    popped = self.skip_stack.pop()
                    if popped == tag:
                        break
            return

        if self.degree_row_stack:
            top = self.degree_row_stack[-1]
            if top["in_cell"]:
                top["cell_depth"] = int(top["cell_depth"]) - 1
                if int(top["cell_depth"]) <= 0:
                    raw_cell = "".join(top["cell_buf"])  # type: ignore[arg-type]
                    cell_text = " ".join(raw_cell.split())
                    cell_text = re.sub(r"\s*\+$", "", cell_text).strip()
                    top["cells"].append(cell_text)  # type: ignore[union-attr]
                    top["in_cell"] = False
                    top["cell_buf"] = []
                top["depth"] = int(top["depth"]) - 1
                return

            top["depth"] = int(top["depth"]) - 1
            if int(top["depth"]) <= 0:
                self._flush_degree_cells(top)
                self.degree_row_stack.pop()
                return

        if tag in _HEADING_TAGS and self.heading_level is not None:
            heading_text = " ".join("".join(self.heading_buf).split())
            level = self.heading_level
            self.heading_level = None
            self.heading_buf = []
            if heading_text:
                self.tokens.append(f"\n\n{'#' * level} {heading_text}\n\n")
        elif tag in ("th", "td") and self.in_cell:
            cell_text = " ".join("".join(self.cell_buf).split())
            self.in_cell = False
            self.cell_buf = []
            self.row_cells.append(cell_text)
        elif tag == "tr" and self.in_table:
            if any(self.row_cells):
                self.tokens.append(" | ".join(self.row_cells) + "\n")
            self.row_cells = []
        elif tag == "table" and self.in_table:
            self.in_table = False
            self.tokens.append("\n")
        elif tag in _BLOCK_TAGS:
            self._emit("\n\n")

        if self.has_main and tag == "main":
            self.main_depth -= 1
            if self.main_depth <= 0:
                self.in_main = False

    def handle_data(self, data: str) -> None:
        if not self.in_main or self.skip_stack:
            return
        self._emit(data)


def clean_text_deterministic(text: str) -> str:
    """Normalize unicode, whitespace, and newlines deterministically."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")
    lines = []
    for raw_line in text.split("\n"):
        collapsed = re.sub(r"[ \t]+", " ", raw_line).strip()
        lines.append(collapsed)
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return (joined + "\n") if joined else ""


_DEAD_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:skip to main content|download as pdf|back to top|return to top|"
    r"click here(?: for more details)?\.?|program chart and/or course flow chart)\s*$",
    re.IGNORECASE,
)
_REPEATABLE_TABLE_HEADER_RE = re.compile(r"^item #\s*\|\s*title\s*\|\s*units$", re.IGNORECASE)


def normalize_html(raw_html: str) -> str:
    """Normalize an HTML document into deterministic plain text with markdown headings."""
    has_main = bool(re.search(r"<main\b", raw_html, flags=re.IGNORECASE))
    parser = _MainHtmlExtractor(has_main=has_main)
    parser.feed(raw_html)
    parser.close()
    cleaned = clean_text_deterministic("".join(parser.tokens))
    out_lines: list[str] = []
    seen_table_header_in_section = False
    for line in cleaned.split("\n"):
        stripped = line.strip()
        if _DEAD_BOILERPLATE_LINE_RE.match(stripped):
            continue
        if stripped.startswith("#"):
            seen_table_header_in_section = False
        elif _REPEATABLE_TABLE_HEADER_RE.match(stripped):
            if seen_table_header_in_section:
                continue
            seen_table_header_in_section = True
        out_lines.append(line)
    return clean_text_deterministic("\n".join(out_lines))


def _is_pdf_heading(line: str, prev_line: str | None) -> bool:
    alpha_count = sum(1 for ch in line if ch.isalpha())
    if alpha_count >= 3 and line == line.upper() and not line.endswith(".") and len(line) <= 100:
        return True
    if _SECTION_HEADING_RE.match(line) and not _SENTENCE_END_RE.search(line) and len(line) <= 90:
        return True
    if (
        len(line) <= 65
        and alpha_count >= 3
        and not re.search(r"[.,;?!:]$", line)
        and line[0].isupper()
        and (prev_line is None or bool(_SENTENCE_END_RE.search(prev_line)))
    ):
        words = line.split()
        # Distinguish short title-case headings from wrapped lower/mixed fragments
        if len(words) <= 9 and sum(1 for w in words if w[0].isupper()) >= max(1, len(words) // 2):
            return True
    return False


def _merge_pdf_block(block: list[str]) -> list[str]:
    if not block:
        return []
    max_len = max(len(line) for line in block)
    short_cutoff = max(68, int(max_len * 0.78))

    paragraphs: list[str] = []
    buf = ""
    prev_line: str | None = None
    prev_was_heading = False

    for line in block:
        curr_is_heading = _is_pdf_heading(line, prev_line)
        curr_is_list = bool(_LIST_START_RE.match(line))

        should_break = (
            not buf
            or curr_is_heading
            or curr_is_list
            or prev_was_heading
            or (
                prev_line is not None
                and bool(_SENTENCE_END_RE.search(prev_line))
                and len(prev_line) < short_cutoff
            )
        )

        if should_break:
            if buf:
                paragraphs.append(buf)
            buf = line
        elif buf.endswith("-") and line and line[0].isalnum():
            buf = buf + line
        else:
            buf = buf + " " + line

        prev_line = line
        prev_was_heading = curr_is_heading

    if buf:
        paragraphs.append(buf)
    return paragraphs


def normalize_pdf_text(pages_text: list[str]) -> str:
    """Normalize extracted PDF page texts: strip TOC/page numbers and unwrap paragraphs."""
    cleaned_pages: list[str] = []
    for raw_page in pages_text:
        norm = clean_text_deterministic(raw_page)
        if not norm:
            continue
        lines = norm.split("\n")
        kept: list[str] = []
        had_toc_dot_leader = False
        for line in lines:
            if not line:
                kept.append("")
                continue
            if _PAGE_NUM_RE.match(line):
                continue
            if _TOC_DOT_LEADER_RE.search(line):
                had_toc_dot_leader = True
                continue
            kept.append(line)

        if had_toc_dot_leader:
            kept = [ln for ln in kept if ln.upper() != "TABLE OF CONTENTS"]

        page_text = "\n".join(kept).strip()
        if page_text:
            cleaned_pages.append(page_text)

    # Combine pages, joining mid-sentence page breaks without creating artificial paragraph breaks
    combined_lines: list[str] = []
    for page in cleaned_pages:
        page_lines = page.split("\n")
        if combined_lines:
            last_non_empty = next((ln for ln in reversed(combined_lines) if ln), "")
            if last_non_empty and (
                _SENTENCE_END_RE.search(last_non_empty) or _is_pdf_heading(last_non_empty, None)
            ):
                combined_lines.append("")
        combined_lines.extend(page_lines)

    # Split into contiguous non-blank blocks and unwrap lines within paragraphs
    blocks: list[list[str]] = []
    current_block: list[str] = []
    for line in combined_lines:
        if not line:
            if current_block:
                blocks.append(current_block)
                current_block = []
        else:
            current_block.append(line)
    if current_block:
        blocks.append(current_block)

    paragraphs: list[str] = []
    for block in blocks:
        paragraphs.extend(_merge_pdf_block(block))

    return clean_text_deterministic("\n\n".join(paragraphs))


def normalize_pdf(pdf_path: Path) -> tuple[str, list[str]]:
    """Extract and deterministically normalize text from a PDF file via pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    warnings: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        if not clean_text_deterministic(txt).strip():
            warnings.append(f"empty text on page {page_num}")
        pages.append(txt)
    return normalize_pdf_text(pages), warnings


def sha256_text(text: str) -> str:
    """Return SHA-256 hex digest of UTF-8 normalized text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
