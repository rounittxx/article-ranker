"""Unit tests for SearchService."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.config.settings import Settings
from app.schemas.models import (
    ArticleData,
    BatchSearchRequest,
    RankedArticle,
    SearchRequest,
)
from app.services.search import SearchService


@pytest.mark.asyncio
async def test_search_service_success(settings, sample_articles):
    # Mock all the components of SearchService
    with patch("app.services.search.ArticleScraper") as mock_scraper_cls, \
         patch("app.services.search.BM25Retriever") as mock_bm25_cls, \
         patch("app.services.search.BiEncoderRetriever") as mock_biencoder_cls, \
         patch("app.services.search.CrossEncoderReranker") as mock_reranker_cls, \
         patch("app.services.search.RankingEngine") as mock_ranker_cls:

        # Setup mock instances
        mock_scraper = mock_scraper_cls.return_value
        mock_scraper.scrape_urls = AsyncMock(return_value=sample_articles)

        mock_bm25 = mock_bm25_cls.return_value
        mock_bm25.retrieve = MagicMock(return_value=[(0, 0.8), (1, 0.5)])

        mock_biencoder = mock_biencoder_cls.return_value
        mock_biencoder.retrieve = MagicMock(return_value=[(0, 0.9), (1, 0.4)])

        mock_reranker = mock_reranker_cls.return_value
        mock_reranker.rerank = MagicMock(return_value=[(0, 0.95), (1, 0.3)])

        mock_ranker = mock_ranker_cls.return_value
        expected_ranked = [
            RankedArticle(
                rank=1,
                title=sample_articles[0].title,
                url=sample_articles[0].url,
                source=sample_articles[0].source_domain,
                final_score=0.92,
            )
        ]
        mock_ranker.compute_final_ranking = MagicMock(return_value=expected_ranked)

        service = SearchService(settings)

        request = SearchRequest(
            query="AI regulation",
            urls=["https://example.com/ai-regulation", "https://example.com/climate-change"],
            top_n=2,
        )

        response = await service.search(request)

        assert response.query == "AI regulation"
        assert response.total_urls == 2
        assert response.successful_extractions == 5  # scraped articles from mocked scrape_urls (sample_articles has 5)
        assert len(response.results) == 1
        assert response.results[0].title == sample_articles[0].title

        # Verify calls
        mock_scraper.scrape_urls.assert_called_once_with(request.urls)
        mock_bm25.retrieve.assert_called_once()
        mock_biencoder.retrieve.assert_called_once()
        mock_reranker.rerank.assert_called_once()
        mock_ranker.compute_final_ranking.assert_called_once()


@pytest.mark.asyncio
async def test_search_service_no_scraped_articles(settings):
    with patch("app.services.search.ArticleScraper") as mock_scraper_cls:
        mock_scraper = mock_scraper_cls.return_value
        mock_scraper.scrape_urls = AsyncMock(return_value=[])

        service = SearchService(settings)

        request = SearchRequest(
            query="AI regulation",
            urls=["https://example.com/ai-regulation"],
            top_n=2,
        )

        response = await service.search(request)

        assert response.query == "AI regulation"
        assert response.total_urls == 1
        assert response.successful_extractions == 0
        assert len(response.results) == 0


@pytest.mark.asyncio
async def test_search_service_no_bm25_candidates(settings, sample_articles):
    with patch("app.services.search.ArticleScraper") as mock_scraper_cls, \
         patch("app.services.search.BM25Retriever") as mock_bm25_cls, \
         patch("app.services.search.BiEncoderRetriever") as mock_biencoder_cls:

        mock_scraper = mock_scraper_cls.return_value
        mock_scraper.scrape_urls = AsyncMock(return_value=sample_articles)

        mock_bm25 = mock_bm25_cls.return_value
        mock_bm25.retrieve = MagicMock(return_value=[])

        service = SearchService(settings)

        request = SearchRequest(
            query="AI regulation",
            urls=["https://example.com/ai-regulation"],
            top_n=2,
        )

        response = await service.search(request)

        assert response.query == "AI regulation"
        assert len(response.results) == 0


@pytest.mark.asyncio
async def test_search_service_batch_success(settings, sample_articles):
    with patch("app.services.search.ArticleScraper") as mock_scraper_cls, \
         patch("app.services.search.BM25Retriever") as mock_bm25_cls, \
         patch("app.services.search.BiEncoderRetriever") as mock_biencoder_cls, \
         patch("app.services.search.CrossEncoderReranker") as mock_reranker_cls, \
         patch("app.services.search.RankingEngine") as mock_ranker_cls:

        mock_scraper = mock_scraper_cls.return_value
        mock_scraper.scrape_urls = AsyncMock(return_value=sample_articles)

        mock_bm25 = mock_bm25_cls.return_value
        mock_bm25.retrieve = MagicMock(return_value=[(0, 0.8)])

        mock_biencoder = mock_biencoder_cls.return_value
        mock_biencoder.retrieve = MagicMock(return_value=[(0, 0.9)])

        mock_reranker = mock_reranker_cls.return_value
        mock_reranker.rerank = MagicMock(return_value=[(0, 0.95)])

        mock_ranker = mock_ranker_cls.return_value
        mock_ranker.compute_final_ranking = MagicMock(
            return_value=[
                RankedArticle(
                    rank=1,
                    title=sample_articles[0].title,
                    url=sample_articles[0].url,
                    source=sample_articles[0].source_domain,
                    final_score=0.92,
                )
            ]
        )

        service = SearchService(settings)

        request = BatchSearchRequest(
            queries=["AI regulation", "climate"],
            urls=["https://example.com/ai-regulation"],
            top_n=2,
        )

        response = await service.batch_search(request)

        assert len(response.results) == 2
        assert response.results[0].query == "AI regulation"
        assert response.results[0].successful_extractions == 5
        assert response.results[1].query == "climate"
        assert response.results[1].successful_extractions == 5
        assert len(response.results[0].results) == 1
        assert response.total_processing_time >= 0

        mock_scraper.scrape_urls.assert_called_once_with(request.urls)
        assert mock_bm25.retrieve.call_count == 2


@pytest.mark.asyncio
async def test_search_service_batch_no_scraped_articles(settings):
    with patch("app.services.search.ArticleScraper") as mock_scraper_cls:
        mock_scraper = mock_scraper_cls.return_value
        mock_scraper.scrape_urls = AsyncMock(return_value=[])

        service = SearchService(settings)

        request = BatchSearchRequest(
            queries=["AI regulation", "climate"],
            urls=["https://example.com/ai-regulation"],
            top_n=2,
        )

        response = await service.batch_search(request)

        assert len(response.results) == 2
        assert response.results[0].successful_extractions == 0
        assert len(response.results[0].results) == 0
        assert response.results[1].successful_extractions == 0
        assert len(response.results[1].results) == 0
