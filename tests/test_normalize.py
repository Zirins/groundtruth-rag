"""Unit tests for deterministic HTML normalization."""

from app.ingestion.normalize import NORMALIZER_VERSION, normalize_html, sha256_text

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


def test_normalize_html_is_byte_identical_across_runs() -> None:
    first = normalize_html(SAMPLE_HTML)
    second = normalize_html(SAMPLE_HTML)
    assert first == second
    assert sha256_text(first) == sha256_text(second)
    assert isinstance(NORMALIZER_VERSION, str) and NORMALIZER_VERSION
