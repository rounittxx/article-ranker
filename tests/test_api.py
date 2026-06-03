"""Integration tests for API endpoints with mocked services."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.schemas.models import (
    BatchSearchResponse,
    HealthResponse,
    RankedArticle,
    SearchResponse,
)


def _make_search_response(query: str = "test") -> SearchResponse:
    """Build a realistic SearchResponse for mocking."""
    return SearchResponse(
        query=query,
        total_urls=5,
        successful_extractions=4,
        results=[
            RankedArticle(
                rank=1,
                title="Top Article",
                url="https://example.com/top",
                source="example.com",
                published_date="2024-06-15",
                bm25_score=0.9,
                bi_encoder_score=0.85,
                cross_encoder_score=0.92,
                final_score=0.89,
                snippet="This is the top article snippet…",
            ),
        ],
        processing_time={"scraping": 1.2, "bm25": 0.05, "total": 1.8},
    )


@pytest.fixture
def mock_search_service():
    """Return a mock SearchService with pre-configured responses."""
    service = MagicMock()

    async def mock_search(request):
        return _make_search_response(query=request.query)

    async def mock_batch_search(request):
        return BatchSearchResponse(
            results=[_make_search_response(q) for q in request.queries],
            total_processing_time=3.5,
        )

    service.search = mock_search
    service.batch_search = mock_batch_search
    service.settings = MagicMock()
    service.settings.app_version = "1.0.0"
    service.settings.bi_encoder_model = "BAAI/bge-small-en-v1.5"
    service.settings.cross_encoder_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    return service


@pytest.fixture
def client(mock_search_service):
    """Create a TestClient with the mocked service injected."""
    # Patch ModelManager to avoid loading real models
    with patch("app.main.ModelManager") as mock_mm, \
         patch("app.main.SearchService", return_value=mock_search_service), \
         patch("app.api.routes.ModelManager") as mock_mm_routes:

        mock_mm.initialize = MagicMock()
        mock_mm.cleanup = MagicMock()
        mock_mm.is_loaded.return_value = True
        mock_mm_routes.is_loaded.return_value = True

        from app.main import app
        from app.api.routes import init_router

        init_router(mock_search_service)

        with TestClient(app) as c:
            yield c


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ("ok", "degraded")
        assert "models_loaded" in data
        assert "version" in data


class TestSearchEndpoint:
    def test_search_returns_results(self, client):
        payload = {
            "query": "AI regulations",
            "urls": ["https://example.com/article1", "https://example.com/article2"],
        }
        response = client.post("/search", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert data["query"] == "AI regulations"
        assert "results" in data
        assert len(data["results"]) > 0
        assert data["results"][0]["rank"] == 1

    def test_search_with_options(self, client):
        payload = {
            "query": "test query",
            "urls": ["https://example.com/a"],
            "top_n": 5,
            "enable_chunking": True,
            "chunk_size": 300,
        }
        response = client.post("/search", json=payload)
        assert response.status_code == 200

    def test_search_missing_query(self, client):
        payload = {"urls": ["https://example.com/a"]}
        response = client.post("/search", json=payload)
        assert response.status_code == 422  # Pydantic validation

    def test_search_missing_urls(self, client):
        payload = {"query": "test"}
        response = client.post("/search", json=payload)
        assert response.status_code == 422

    def test_search_empty_urls(self, client):
        payload = {"query": "test", "urls": []}
        response = client.post("/search", json=payload)
        assert response.status_code == 422


class TestBatchSearchEndpoint:
    def test_batch_search_returns_results(self, client):
        payload = {
            "queries": ["query 1", "query 2"],
            "urls": ["https://example.com/a", "https://example.com/b"],
        }
        response = client.post("/batch-search", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert "results" in data
        assert len(data["results"]) == 2
        assert "total_processing_time" in data

    def test_batch_search_missing_queries(self, client):
        payload = {"urls": ["https://example.com/a"]}
        response = client.post("/batch-search", json=payload)
        assert response.status_code == 422
