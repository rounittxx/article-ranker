"""Unit tests for CrossEncoderReranker with mocked ML models."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.retrieval.reranker import CrossEncoderReranker
from app.schemas.models import ArticleData


class TestCrossEncoderReranker:
    """Tests for the cross-encoder reranking stage."""

    def _make_mock_model(self, scores: list[float] | None = None):
        """Create a mock CrossEncoder that returns specified or random scores."""
        mock = MagicMock()

        def _predict(pairs, **kwargs):
            if scores is not None:
                return np.array(scores, dtype=np.float32)
            return np.random.randn(len(pairs)).astype(np.float32)

        mock.predict.side_effect = _predict
        return mock

    @patch("app.retrieval.reranker.ModelManager")
    def test_rerank_returns_sorted_results(
        self, mock_mm, settings, sample_articles
    ):
        # Predictable scores: article 0 → 0.9, article 1 → 0.1, article 2 → 0.5
        mock_mm.get_cross_encoder.return_value = self._make_mock_model(
            scores=[0.9, 0.1, 0.5]
        )
        reranker = CrossEncoderReranker(settings)

        results = reranker.rerank(
            "AI regulation", sample_articles, [0, 1, 2]
        )

        assert len(results) == 3
        # Should be sorted descending
        assert results[0] == (0, pytest.approx(0.9, abs=0.01))
        assert results[1] == (2, pytest.approx(0.5, abs=0.01))
        assert results[2] == (1, pytest.approx(0.1, abs=0.01))

    @patch("app.retrieval.reranker.ModelManager")
    def test_rerank_empty_candidates(self, mock_mm, settings, sample_articles):
        mock_mm.get_cross_encoder.return_value = self._make_mock_model()
        reranker = CrossEncoderReranker(settings)

        results = reranker.rerank("query", sample_articles, [])
        assert results == []

    @patch("app.retrieval.reranker.ModelManager")
    def test_rerank_returns_all_candidates(
        self, mock_mm, settings, sample_articles
    ):
        """Unlike bi-encoder, cross-encoder returns ALL candidates (no top-k)."""
        mock_mm.get_cross_encoder.return_value = self._make_mock_model()
        reranker = CrossEncoderReranker(settings)

        candidates = [0, 1, 2, 3, 4]
        results = reranker.rerank("query", sample_articles, candidates)

        assert len(results) == len(candidates)
        returned_indices = {idx for idx, _ in results}
        assert returned_indices == set(candidates)

    @patch("app.retrieval.reranker.ModelManager")
    def test_rerank_single_candidate(
        self, mock_mm, settings, sample_articles
    ):
        mock_mm.get_cross_encoder.return_value = self._make_mock_model(
            scores=[0.75]
        )
        reranker = CrossEncoderReranker(settings)

        results = reranker.rerank("query", sample_articles, [3])
        assert len(results) == 1
        assert results[0][0] == 3
        assert results[0][1] == pytest.approx(0.75, abs=0.01)

    @patch("app.retrieval.reranker.ModelManager")
    def test_rerank_content_truncation(
        self, mock_mm, settings, sample_articles
    ):
        """Verify that very long articles are truncated before scoring."""
        mock_model = self._make_mock_model(scores=[0.5])
        mock_mm.get_cross_encoder.return_value = mock_model
        reranker = CrossEncoderReranker(settings)

        # Create an article with extremely long content
        long_article = ArticleData(
            url="https://example.com/long",
            title="Long Article",
            content="word " * 10000,
            source_domain="example.com",
            extraction_method="trafilatura",
            word_count=10000,
        )

        reranker.rerank("query", [long_article], [0])

        # Verify the model received truncated content
        call_args = mock_model.predict.call_args[0][0]
        doc_text = call_args[0][1]
        assert len(doc_text) <= 2001  # 2000 chars + possible whitespace
