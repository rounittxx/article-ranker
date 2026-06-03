"""Unit tests for BiEncoderRetriever with mocked ML models."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.retrieval.biencoder import BiEncoderRetriever
from app.schemas.models import ArticleData


class TestBiEncoderRetriever:
    """Tests for the bi-encoder semantic retrieval stage."""

    def _make_mock_model(self, dim: int = 384):
        """Create a mock SentenceTransformer that returns random normalised embeddings."""
        mock = MagicMock()

        def _encode(texts, **kwargs):
            n = len(texts) if isinstance(texts, list) else 1
            vecs = np.random.randn(n, dim).astype(np.float32)
            # L2-normalise
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / norms

        mock.encode.side_effect = _encode
        return mock

    @patch("app.retrieval.biencoder.ModelManager")
    def test_retrieve_returns_results(
        self, mock_mm, settings, sample_articles
    ):
        mock_mm.get_bi_encoder.return_value = self._make_mock_model()
        retriever = BiEncoderRetriever(settings)

        candidate_indices = [0, 1, 2, 3, 4]
        results = retriever.retrieve(
            "AI regulation", sample_articles, candidate_indices
        )

        assert len(results) > 0
        for idx, score in results:
            assert idx in candidate_indices
            assert isinstance(score, float)

    @patch("app.retrieval.biencoder.ModelManager")
    def test_retrieve_respects_top_k(
        self, mock_mm, settings, sample_articles
    ):
        mock_mm.get_bi_encoder.return_value = self._make_mock_model()
        retriever = BiEncoderRetriever(settings)

        candidate_indices = [0, 1, 2, 3, 4]
        results = retriever.retrieve(
            "query", sample_articles, candidate_indices, top_k=2
        )

        assert len(results) <= 2

    @patch("app.retrieval.biencoder.ModelManager")
    def test_retrieve_empty_candidates(self, mock_mm, settings, sample_articles):
        mock_mm.get_bi_encoder.return_value = self._make_mock_model()
        retriever = BiEncoderRetriever(settings)

        results = retriever.retrieve("query", sample_articles, [])
        assert results == []

    @patch("app.retrieval.biencoder.ModelManager")
    def test_retrieve_sorts_descending(
        self, mock_mm, settings, sample_articles
    ):
        mock_mm.get_bi_encoder.return_value = self._make_mock_model()
        retriever = BiEncoderRetriever(settings)

        candidate_indices = [0, 1, 2, 3, 4]
        results = retriever.retrieve(
            "search query", sample_articles, candidate_indices, top_k=5
        )

        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    @patch("app.retrieval.biencoder.ModelManager")
    def test_retrieve_single_candidate(
        self, mock_mm, settings, sample_articles
    ):
        mock_mm.get_bi_encoder.return_value = self._make_mock_model()
        retriever = BiEncoderRetriever(settings)

        results = retriever.retrieve("query", sample_articles, [2])
        assert len(results) == 1
        assert results[0][0] == 2

    @patch("app.retrieval.biencoder.ModelManager")
    def test_bge_query_prefix_applied(
        self, mock_mm, settings, sample_articles
    ):
        """When the model name contains 'bge', the query should be prefixed."""
        mock_model = self._make_mock_model()
        mock_mm.get_bi_encoder.return_value = mock_model
        retriever = BiEncoderRetriever(settings)

        retriever.retrieve("test query", sample_articles, [0])

        # First call to encode is for the query
        query_call = mock_model.encode.call_args_list[0]
        query_text = query_call[0][0][0]  # First positional arg, first element
        assert "Represent this sentence" in query_text
