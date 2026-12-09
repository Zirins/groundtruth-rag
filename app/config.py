"""Pipeline configuration dataclass varied across retrieval/generation experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

RetrievalMode = Literal["vector", "hybrid"]


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration for a single RAG experiment run."""

    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    retrieval_mode: RetrievalMode = "vector"
    rerank: bool = False
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    llm_model: str = "unselected"
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.retrieval_mode not in ("vector", "hybrid"):
            raise ValueError(f"Unsupported retrieval_mode: {self.retrieval_mode!r}")
        if self.temperature != 0.0:
            raise ValueError("temperature must be 0.0 for deterministic experiment runs")

    def config_hash(self) -> str:
        """Return a short deterministic SHA-256 prefix for run filenames and DB tracking."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
