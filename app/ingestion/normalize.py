"""Deterministic raw HTML/PDF -> clean UTF-8 text normalizer."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

NORMALIZER_VERSION = "1.0.0"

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


def _should_skip_attrs(tag: str, attrs: dict[str, str]) -> bool:
    if tag in _SKIP_TAGS:
        return True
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

    def _emit(self, text: str) -> None:
        if self.heading_level is not None:
            self.heading_buf.append(text)
        elif self.in_cell:
            self.cell_buf.append(text)
        else:
            self.tokens.append(text)

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs = {k.lower(): (v or "") for k, v in attrs_list}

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

        if _should_skip_attrs(tag, attrs):
            if tag not in _VOID_TAGS:
                self.skip_stack.append(tag)
            return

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


def normalize_html(raw_html: str) -> str:
    """Normalize an HTML document into deterministic plain text with markdown headings."""
    has_main = bool(re.search(r"<main\b", raw_html, flags=re.IGNORECASE))
    parser = _MainHtmlExtractor(has_main=has_main)
    parser.feed(raw_html)
    parser.close()
    raw_text = "".join(parser.tokens)
    # Remove stray Drupal skip/UI lines if any survived outside nav
    raw_text = re.sub(r"(?m)^Skip to main content\s*$", "", raw_text)
    raw_text = re.sub(r"(?m)^Download as PDF\s*$", "", raw_text)
    return clean_text_deterministic(raw_text)


def normalize_pdf(pdf_path: Path) -> tuple[str, list[str]]:
    """Extract and deterministically normalize text from a PDF file via pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    warnings: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        cleaned_page = clean_text_deterministic(txt).strip()
        if not cleaned_page:
            warnings.append(f"empty text on page {page_num}")
        else:
            pages.append(cleaned_page)
    combined = clean_text_deterministic("\n\n".join(pages))
    return combined, warnings


def sha256_text(text: str) -> str:
    """Return SHA-256 hex digest of UTF-8 normalized text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
