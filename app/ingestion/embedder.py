"""Local open-source embedding wrapper (no external API calls)."""

from __future__ import annotations

from typing import Protocol

from app.config import DEFAULT_EMBEDDING_MODEL

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_EMBEDDING_DIM = 384


class Embedder(Protocol):
    """Minimal embedder interface so ingestion/retrieval can be tested without model downloads."""

    model_id: str
    dim: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Local sentence-transformers embedder; uses CUDA if detected, otherwise CPU."""

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        *,
        batch_size: int = 64,
        device: str | None = None,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = SentenceTransformer(model_id, device=self.device)
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise ValueError(f"Could not determine embedding dimension for {model_id!r}")
        self.dim = int(dim)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vecs]

    def embed_query(self, query: str) -> list[float]:
        prefixed = f"{BGE_QUERY_PREFIX}{query}" if "bge-" in self.model_id.lower() else query
        vecs = self._model.encode(
            [prefixed],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs[0].tolist()
