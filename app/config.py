"""Pipeline configuration dataclass varied across retrieval/generation experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

RetrievalMode = Literal["dense", "fulltext", "hybrid"]
ChunkerType = Literal["fixed", "heading"]

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration for a single RAG experiment run."""

    chunker: ChunkerType = "fixed"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    retrieval_mode: RetrievalMode = "dense"
    rrf_k: int = 60
    hybrid_candidate_k: int = 20
    rerank: bool = False
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    llm_model: str = "unselected"
    temperature: float = 0.0
    span_overlap_threshold: float = 0.8

    def __post_init__(self) -> None:
        if self.chunker not in ("fixed", "heading"):
            raise ValueError(f"Unsupported chunker: {self.chunker!r}")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.retrieval_mode not in ("dense", "fulltext", "hybrid"):
            raise ValueError(f"Unsupported retrieval_mode: {self.retrieval_mode!r}")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if self.hybrid_candidate_k <= 0:
            raise ValueError("hybrid_candidate_k must be positive")
        if self.temperature != 0.0:
            raise ValueError("temperature must be 0.0 for deterministic experiment runs")
        if not (0.0 < self.span_overlap_threshold <= 1.0):
            raise ValueError("span_overlap_threshold must be in (0.0, 1.0]")

    def index_config_id(self) -> str:
        """Return a deterministic 12-char SHA-256 ID for the chunking + embedding index."""
        payload = json.dumps(
            {
                "chunker": self.chunker,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "embedding_model": self.embedding_model,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def config_hash(self) -> str:
        """Return a short deterministic SHA-256 prefix for run filenames and DB tracking."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
