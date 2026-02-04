"""Wrapper for loading a Hugging Face embedding model and embedding text."""

from __future__ import annotations

from typing import Any

DEFAULT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def get_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """Return an Embedder that uses the given Hugging Face model."""
    from sentence_transformers import SentenceTransformer

    model: Any = SentenceTransformer(model_name)
    return Embedder(model)


class Embedder:
    """Embeds lists of strings using a SentenceTransformer model."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def __call__(self, texts: list[str]) -> list[list[float]]:
        """Embed each string; return list of embedding vectors."""
        if not texts:
            return []
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return [e.tolist() for e in embeddings]
