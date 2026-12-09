"""Unit tests for deterministic HTML and PDF normalization."""

from app.ingestion.normalize import (
    NORMALIZER_VERSION,
    normalize_html,
    normalize_pdf_text,
    sha256_text,
)

SAMPLE_HTML = """<!doctype html>
<html>
<head><title>Grading Policies | Worcester Polytechnic Institute</title></head>
<body>
  <header><nav>Top Nav Link</nav></header>
  <main>
    <header class="node-header">
      <nav class="breadcrumb" aria-label="Breadcrumb"><a href="/">Home</a></nav>
      <h1>Grading Policies</h1>
      <div class="pdf-link"><img src="icon.png" alt=""><a href="/node/1/download-pdf">Download as PDF</a></div>
    </header>
    <div class="wpi-contact">Location: Unity Hall</div>
    <p>Courses are graded A, B, C, or NR.</p>
    <h2>Grade Table</h2>
    <table>
      <tr><th>Grade</th><th>Meaning</th></tr>
      <tr><td>A</td><td>Excellent</td></tr>
      <tr><td>NR</td><td>No Record</td></tr>
    </table>
    <ul>
      <li>First item</li>
      <li>Second item</li>
    </ul>
  </main>
  <footer>© 2026 Worcester Polytechnic Institute</footer>
</body>
</html>
"""

SAMPLE_CLEANCATALOG_COURSES = """<!doctype html>
<html>
<body>
  <main>
    <h1>Computer Science Major</h1>
    <div class="row degree-row degree-row-header">
      <div class="col-3">Item #</div>
      <div class="col-7">Title</div>
      <div class="col-2">Units</div>
    </div>
    <article class="node node--type-class node--view-mode-course-table-item row degree-row">
      <div class="col-3"><a href="/cs/cs-1101">CS 1101</a></div>
      <div class="col-7"><a href="/cs/cs-1101"><span>Introduction to Program Design</span></a></div>
      <div class="col-2"><span>1/3</span></div>
    </article>
    <div class="row degree-row degree-row-subtotal">
      <div class="col-10">Minimum Units</div>
      <div class="col-2">1/3</div>
    </div>
  </main>
</body>
</html>
"""


def test_normalize_html_strips_boilerplate_and_keeps_headings_and_tables() -> None:
    out = normalize_html(SAMPLE_HTML)
    assert "Top Nav Link" not in out
    assert "Download as PDF" not in out
    assert "Unity Hall" not in out
    assert "Home" not in out
    assert "# Grading Policies" in out
    assert "## Grade Table" in out
    assert "Grade | Meaning" in out
    assert "A | Excellent" in out
    assert "- First item" in out


def test_normalize_html_renders_cleancatalog_course_rows_on_one_line() -> None:
    out = normalize_html(SAMPLE_CLEANCATALOG_COURSES)
    assert "# Computer Science Major" in out
    assert "Item # | Title | Units" in out
    assert "CS 1101 | Introduction to Program Design | 1/3" in out
    assert "Minimum Units | 1/3" in out


def test_normalize_html_strips_dead_links_and_deduplicates_table_headers() -> None:
    html = """<!doctype html><html><body><main>
      <h1>Major</h1>
      <div class="row degree-row degree-row-header">
        <div class="col-3">Item #</div><div class="col-7">Title</div><div class="col-2">Units</div>
      </div>
      <div class="row degree-row degree-row-header">
        <div class="col-3">Item #</div><div class="col-7">Title</div><div class="col-2">Units</div>
      </div>
      <p>Click here for more details.</p>
      <p>Program Chart and/or Course Flow Chart</p>
      <h2>Second Section</h2>
      <div class="row degree-row degree-row-header">
        <div class="col-3">Item #</div><div class="col-7">Title</div><div class="col-2">Units</div>
      </div>
    </main></body></html>"""
    out = normalize_html(html)
    assert "Click here for more details." not in out
    assert "Program Chart and/or Course Flow Chart" not in out
    assert out.count("Item # | Title | Units") == 2


def test_normalize_pdf_text_unwraps_lines_and_strips_toc_and_page_numbers() -> None:
    pages = [
        (
            "TABLE OF CONTENTS\n"
            "I. Introduction ........................................................................ 1\n"
            "II. Conduct Rules .......................................................................\n"
        ),
        (
            "1\n\n"
            "I. INTRODUCTION\n"
            "Students are expected to read and understand the full policy\n"
            "contained in this handbook and follow all co-\n"
            "curricular rules.\n"
            "The office reviews this document each year.\n"
            "1. First rule applies to all students.\n"
            "2. Second rule applies on campus.\n"
        ),
    ]
    out = normalize_pdf_text(pages)
    assert "TABLE OF CONTENTS" not in out
    assert "...." not in out
    assert "\n1\n" not in f"\n{out}\n"
    assert "I. INTRODUCTION\n\n" in out
    assert (
        "Students are expected to read and understand the full policy "
        "contained in this handbook and follow all co-curricular rules."
    ) in out
    assert "The office reviews this document each year." in out
    assert "1. First rule applies to all students.\n\n2. Second rule applies on campus." in out


def test_normalize_is_byte_identical_across_runs() -> None:
    first = normalize_html(SAMPLE_HTML)
    second = normalize_html(SAMPLE_HTML)
    assert first == second
    assert sha256_text(first) == sha256_text(second)
    assert NORMALIZER_VERSION == "1.0.1"
