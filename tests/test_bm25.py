"""Unit tests for BM25Retriever."""

from __future__ import annotations

from app.retrieval.bm25 import BM25Retriever
from app.schemas.models import ArticleData


class TestBM25Retriever:
    """Tests for the BM25 sparse retrieval stage."""

    def test_retrieve_returns_results(
        self, settings, sample_articles, sample_query
    ):
        retriever = BM25Retriever(settings)
        results = retriever.retrieve(sample_query, sample_articles)

        assert len(results) > 0
        # Each result is (article_index, score)
        for idx, score in results:
            assert 0 <= idx < len(sample_articles)
            assert isinstance(score, float)

    def test_retrieve_respects_top_k(self, settings, sample_articles):
        retriever = BM25Retriever(settings)
        results = retriever.retrieve("regulation", sample_articles, top_k=2)

        assert len(results) <= 2

    def test_retrieve_empty_articles(self, settings):
        retriever = BM25Retriever(settings)
        results = retriever.retrieve("any query", [])

        assert results == []

    def test_retrieve_ranking_order(self, settings, sample_articles):
        """The AI regulation article should rank highest for an AI query."""
        retriever = BM25Retriever(settings)
        results = retriever.retrieve("AI regulations Europe artificial intelligence", sample_articles)

        assert len(results) > 0
        # Results should be sorted descending by score
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

        # The first article (index 0) is about AI regulation — it should be
        # among the top results.
        top_indices = [idx for idx, _ in results[:3]]
        assert 0 in top_indices, (
            f"Expected AI regulation article (index 0) in top 3, got {top_indices}"
        )

    def test_tokenize(self, settings):
        retriever = BM25Retriever(settings)
        tokens = retriever._tokenize("Hello, World! This is a TEST.")

        assert "hello" in tokens
        assert "world" in tokens
        assert "test" in tokens
        # Punctuation should be removed
        assert "," not in tokens
        assert "!" not in tokens

    def test_retrieve_sorts_descending(self, settings, sample_articles):
        retriever = BM25Retriever(settings)
        results = retriever.retrieve("climate change sea levels", sample_articles)

        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_retrieve_empty_query(self, settings, sample_articles):
        retriever = BM25Retriever(settings)
        # Query that tokenizes to nothing meaningful
        results = retriever.retrieve("", sample_articles)
        assert results == []
