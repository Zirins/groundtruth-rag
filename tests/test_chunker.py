"""Unit tests for hand-rolled fixed and heading-aware chunkers."""

from app.config import PipelineConfig
from app.ingestion.chunker import chunk_document

SYNTHETIC_DOC = (
    "# Policy Overview\n\n"
    "Widgets must be inspected every Tuesday morning before shipment.\n\n"
    "## Section One\n\n"
    + ("Alpha beta gamma delta epsilon zeta eta theta iota kappa. " * 8)
    + "\n\n## Section Two\n\n"
    "Short closing rule for section two.\n"
)


def test_fixed_chunker_respects_size_overlap_and_exact_offsets() -> None:
    cfg = PipelineConfig(chunker="fixed", chunk_size=120, chunk_overlap=25)
    chunks = chunk_document("doc_syn", SYNTHETIC_DOC, cfg)
    assert len(chunks) >= 4

    for idx, ch in enumerate(chunks):
        assert ch.doc_id == "doc_syn"
        assert ch.ordinal == idx
        assert len(ch.text) <= cfg.chunk_size
        assert SYNTHETIC_DOC[ch.char_start : ch.char_end] == ch.text

    # Adjacent chunks should overlap in character offsets
    overlaps = [
        chunks[i].char_end - chunks[i + 1].char_start
        for i in range(len(chunks) - 1)
    ]
    assert any(ov > 0 for ov in overlaps)


def test_heading_chunker_splits_on_headings_caps_long_sections_and_keeps_offsets() -> None:
    cfg = PipelineConfig(chunker="heading", chunk_size=180, chunk_overlap=30)
    chunks = chunk_document("doc_syn", SYNTHETIC_DOC, cfg)
    assert len(chunks) >= 4

    for idx, ch in enumerate(chunks):
        assert ch.ordinal == idx
        assert len(ch.text) <= cfg.chunk_size
        assert SYNTHETIC_DOC[ch.char_start : ch.char_end] == ch.text

    # First chunk should be the short "# Policy Overview" section on its own
    assert chunks[0].text.startswith("# Policy Overview")
    assert "## Section One" not in chunks[0].text
    # Last chunk should be the short "## Section Two" section on its own
    assert chunks[-1].text.startswith("## Section Two")
