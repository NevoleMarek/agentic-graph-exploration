"""Unit tests for embeddings module: Embedder class."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pytest

from agentic_graph_exploration.embeddings import DEFAULT_MODEL, Embedder


class EncodeModel(Protocol):
    """Protocol for a model with encode() like SentenceTransformer."""

    def encode(
        self, texts: list[str], *, convert_to_numpy: bool = True
    ) -> np.ndarray[Any, Any]: ...


class TestEmbedder:
    """Tests for Embedder with a mock model."""

    @pytest.fixture
    def mock_model(self) -> EncodeModel:
        """Model that returns fixed 3-dim vectors per input."""

        class MockModel:
            def encode(
                self, texts: list[str], *, convert_to_numpy: bool = True
            ) -> np.ndarray[Any, Any]:
                # One vector per text: [i, i, i] for i in range(len(texts))
                return np.array([[float(i), float(i), float(i)] for i in range(len(texts))])

        return MockModel()

    @pytest.fixture
    def embedder(self, mock_model: EncodeModel) -> Embedder:
        return Embedder(mock_model)

    def test_empty_list_returns_empty(self, embedder: Embedder) -> None:
        assert embedder([]) == []

    def test_single_text_returns_one_vector(self, embedder: Embedder) -> None:
        result = embedder(['hello'])
        assert len(result) == 1
        assert result[0] == [0.0, 0.0, 0.0]

    def test_multiple_texts_return_list_of_vectors(self, embedder: Embedder) -> None:
        result = embedder(['a', 'b', 'c'])
        assert len(result) == 3
        assert result[0] == [0.0, 0.0, 0.0]
        assert result[1] == [1.0, 1.0, 1.0]
        assert result[2] == [2.0, 2.0, 2.0]

    def test_embedder_calls_model_encode(self, mock_model: EncodeModel) -> None:
        embedder = Embedder(mock_model)
        embedder(['x', 'y'])
        # Mock encodes by index; we just check it returns lists of lists of float
        out = embedder(['x', 'y'])
        assert all(isinstance(v, list) for v in out)
        assert all(isinstance(x, float) for v in out for x in v)


class TestDefaultModel:
    """Test default model constant."""

    def test_default_model_is_sentence_transformers(self) -> None:
        assert 'MiniLM' in DEFAULT_MODEL or 'sentence' in DEFAULT_MODEL.lower()
