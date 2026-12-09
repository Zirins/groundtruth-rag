"""Grounded prompt. The model may use only the retrieved chunks."""

from __future__ import annotations

from collections.abc import Sequence

from app.retrieval.vector import RetrievedChunk


def build_grounded_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Tell the model to answer only from chunks, cite doc_ids, or abstain."""
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{index}] doc_id={chunk.doc_id} ordinal={chunk.ordinal} score={chunk.score:.4f}\n"
            f"{chunk.text}"
        )
    chunk_text = "\n\n".join(blocks) if blocks else "(no chunks retrieved)"
    return (
        "You answer questions using only the retrieved chunks below.\n"
        "Use only facts that are explicit in those chunks. Do not use outside knowledge.\n"
        "If the chunks do not explicitly answer the question, set abstained to true "
        "and write a short refusal in answer.\n"
        "If the chunks do explicitly answer the question, set abstained to false "
        "and answer concisely from those chunks.\n"
        "citations must be exact doc_id values copied from the chunks you used. "
        "Do not invent doc_ids.\n"
        "If you abstain, citations must be an empty list.\n\n"
        f"Question:\n{question}\n\n"
        f"Chunks:\n{chunk_text}"
    )
