"""Ask pipeline: dense retrieval over the heading 1024/200 index, then a grounded answer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.config import PipelineConfig
from app.generation.llm import DEFAULT_LLM_MODEL, GeminiClient, Generation
from app.generation.prompt import build_grounded_prompt
from app.retrieval.vector import RetrievedChunk

ASK_CONFIG = PipelineConfig(
    chunker="heading",
    chunk_size=1024,
    chunk_overlap=200,
    top_k=10,
    retrieval_mode="dense",
    llm_model=DEFAULT_LLM_MODEL,
    temperature=0.0,
)

EmbedQuery = Callable[[str], list[float]]
RetrieveFn = Callable[[str, list[float] | None, PipelineConfig], list[RetrievedChunk]]


@dataclass(frozen=True)
class AskResult:
    """One /ask result. model is the exact id reported for this call."""

    answer: str
    abstained: bool
    citations: list[str]
    retrieved_chunks: list[dict[str, Any]]
    model: str
    requested_model: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "abstained": self.abstained,
            "citations": list(self.citations),
            "retrieved_chunks": self.retrieved_chunks,
            "model": self.model,
            "requested_model": self.requested_model,
        }


def _chunk_dict(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "ordinal": chunk.ordinal,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "score": chunk.score,
        "text": chunk.text,
    }


def answer_question(
    question: str,
    *,
    embedder: EmbedQuery,
    retriever: RetrieveFn,
    llm: GeminiClient,
    config: PipelineConfig = ASK_CONFIG,
) -> AskResult:
    """Retrieve top-k chunks and ask the model to answer only from them."""
    if config.retrieval_mode == "fulltext":
        query_vec = None
    else:
        query_vec = embedder(question)
    chunks = retriever(question, query_vec, config)
    generation: Generation = llm.generate(build_grounded_prompt(question, chunks))
    reported_model = generation.model_version or generation.model
    return AskResult(
        answer=generation.answer,
        abstained=generation.abstained,
        citations=list(generation.citations),
        retrieved_chunks=[_chunk_dict(chunk) for chunk in chunks],
        model=reported_model,
        requested_model=config.llm_model,
    )
