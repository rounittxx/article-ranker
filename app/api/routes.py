"""
FastAPI route definitions for the Article Retrieval & Ranking System.

Endpoints
---------
POST /search        – Single-query search against a set of URLs.
POST /batch-search  – Multi-query search (scrapes once, ranks per query).
GET  /health        – Liveness / readiness probe.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from app.models.manager import ModelManager
from app.schemas.models import (
    BatchSearchRequest,
    BatchSearchResponse,
    ErrorResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
)
from app.services.search import SearchService
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter()

# ── Service injection ────────────────────────────────────────────────────────

_search_service: SearchService | None = None


def init_router(service: SearchService) -> None:
    """Bind a ``SearchService`` instance to the router.

    Must be called during application startup, before any request is
    served.
    """
    global _search_service
    _search_service = service
    logger.info("router_initialized")


def get_service() -> SearchService:
    """Return the bound ``SearchService``, or raise if not yet initialised."""
    if _search_service is None:
        raise RuntimeError(
            "SearchService not initialized — call init_router() first."
        )
    return _search_service


# ── Endpoints ────────────────────────────────────────────────────────────────


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root() -> str:
    """Return a beautiful interactive sandbox page for the API."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Article Retrieval & Ranking System</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0f111a;
            --card-bg: rgba(22, 28, 45, 0.4);
            --border-color: rgba(255, 255, 255, 0.08);
            --text-primary: #f3f4f6;
            --text-secondary: #9ca3af;
            --accent-primary: #6366f1;
            --accent-glow: rgba(99, 102, 241, 0.15);
            --success: #10b981;
        }
        body {
            margin: 0;
            padding: 0;
            background-color: var(--bg-color);
            color: var(--text-primary);
            font-family: 'Plus Jakarta Sans', sans-serif;
            line-height: 1.6;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
            padding: 40px 20px;
        }
        header {
            text-align: center;
            margin-bottom: 50px;
        }
        .logo {
            font-size: 3rem;
            margin-bottom: 10px;
        }
        h1 {
            font-weight: 700;
            font-size: 2.5rem;
            margin: 0 0 15px 0;
            background: linear-gradient(135deg, #a5b4fc, #6366f1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle {
            font-size: 1.1rem;
            color: var(--text-secondary);
            max-width: 600px;
            margin: 0 auto;
        }
        .grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 40px;
        }
        @media (max-width: 768px) {
            .grid {
                grid-template-columns: 1fr;
            }
        }
        .card {
            background: var(--card-bg);
            backdrop-filter: blur(10px);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 30px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
            transition: transform 0.2s, border-color 0.2s;
        }
        .card:hover {
            border-color: rgba(99, 102, 241, 0.3);
        }
        h2 {
            font-size: 1.3rem;
            margin-top: 0;
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .badge {
            background: var(--accent-glow);
            color: #a5b4fc;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
        }
        .endpoint {
            margin-bottom: 20px;
            padding-bottom: 20px;
            border-bottom: 1px solid var(--border-color);
        }
        .endpoint:last-child {
            margin-bottom: 0;
            padding-bottom: 0;
            border-bottom: none;
        }
        .method {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            font-weight: 700;
            padding: 3px 8px;
            border-radius: 6px;
            margin-right: 10px;
        }
        .method.post {
            background: rgba(16, 185, 129, 0.1);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.2);
        }
        .method.get {
            background: rgba(59, 130, 246, 0.1);
            color: #60a5fa;
            border: 1px solid rgba(59, 130, 246, 0.2);
        }
        .path {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 500;
            color: var(--text-primary);
        }
        .desc {
            font-size: 0.9rem;
            color: var(--text-secondary);
            margin: 8px 0 0 0;
        }
        .btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: var(--accent-primary);
            color: white;
            padding: 12px 24px;
            border-radius: 10px;
            font-weight: 600;
            text-decoration: none;
            transition: opacity 0.2s, transform 0.1s;
            cursor: pointer;
            border: none;
            font-size: 0.95rem;
            width: 100%;
            box-sizing: border-box;
        }
        .btn:hover {
            opacity: 0.9;
        }
        .btn:active {
            transform: scale(0.98);
        }
        .btn-outline {
            background: transparent;
            border: 1px solid var(--border-color);
            color: var(--text-primary);
            margin-top: 15px;
        }
        .btn-outline:hover {
            background: rgba(255, 255, 255, 0.03);
            border-color: rgba(255, 255, 255, 0.15);
        }
        /* Sandbox CSS */
        .form-group {
            margin-bottom: 20px;
        }
        label {
            display: block;
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        input, textarea {
            width: 100%;
            background: rgba(10, 12, 22, 0.6);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 12px;
            color: var(--text-primary);
            font-family: inherit;
            font-size: 0.95rem;
            box-sizing: border-box;
            transition: border-color 0.2s;
        }
        input:focus, textarea:focus {
            outline: none;
            border-color: var(--accent-primary);
        }
        #results-container {
            margin-top: 30px;
            display: none;
        }
        .result-item {
            background: rgba(10, 12, 22, 0.4);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 15px;
            margin-bottom: 15px;
        }
        .result-title {
            font-weight: 600;
            font-size: 1rem;
            color: var(--text-primary);
            margin: 0 0 5px 0;
        }
        .result-meta {
            font-size: 0.8rem;
            color: var(--text-secondary);
            display: flex;
            gap: 15px;
            margin-bottom: 8px;
        }
        .result-snippet {
            font-size: 0.9rem;
            color: #d1d5db;
            background: rgba(0, 0, 0, 0.2);
            padding: 10px;
            border-radius: 6px;
            font-style: italic;
        }
        .loading {
            text-align: center;
            color: var(--text-secondary);
            display: none;
            padding: 20px;
        }
        .spinner {
            border: 3px solid rgba(255,255,255,0.1);
            width: 30px;
            height: 30px;
            border-radius: 50%;
            border-left-color: var(--accent-primary);
            animation: spin 1s linear infinite;
            margin: 0 auto 10px auto;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="logo">🔍</div>
            <h1>Article Retrieval & Ranking System</h1>
            <p class="subtitle">A high-performance lexical & semantic re-ranking pipeline using BM25, Bi-Encoder, and Cross-Encoder architectures.</p>
        </header>

        <div class="grid">
            <!-- Left Panel: Reference & Docs -->
            <div class="card">
                <h2>API Reference <span class="badge">Docs</span></h2>
                
                <div class="endpoint">
                    <span class="method post">POST</span>
                    <span class="path">/search</span>
                    <p class="desc">Rank a list of URLs against a single search query.</p>
                </div>

                <div class="endpoint">
                    <span class="method post">POST</span>
                    <span class="path">/batch-search</span>
                    <p class="desc">Scrapes URLs once and runs the pipeline for multiple queries.</p>
                </div>

                <div class="endpoint">
                    <span class="method get">GET</span>
                    <span class="path">/health</span>
                    <p class="desc">Get server liveness and model initialization state.</p>
                </div>

                <div style="margin-top: 30px;">
                    <a href="/docs" class="btn">View Interactive Swagger Docs</a>
                    <a href="https://github.com/rounittxx/article-ranker" target="_blank" class="btn btn-outline">GitHub Repository</a>
                </div>
            </div>

            <!-- Right Panel: Sandbox -->
            <div class="card">
                <h2>Interactive Sandbox <span class="badge" style="background: rgba(16, 185, 129, 0.15); color: #34d399;">Try it</span></h2>
                <form id="search-form">
                    <div class="form-group">
                        <label for="query">Search Query</label>
                        <input type="text" id="query" required placeholder="e.g. Artificial Intelligence regulations in Europe" value="AI regulation">
                    </div>
                    <div class="form-group">
                        <label for="urls">Article URLs (one per line)</label>
                        <textarea id="urls" rows="5" required placeholder="Paste article URLs here...">https://en.wikipedia.org/wiki/Artificial_Intelligence_Act</textarea>
                    </div>
                    <button type="submit" class="btn">Execute Search Pipeline</button>
                </form>

                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    Fetching, parsing, and ranking articles...
                </div>

                <div id="results-container">
                    <h3 style="font-size: 1.1rem; margin-bottom: 15px;">Ranked Results</h3>
                    <div id="results-list"></div>
                </div>
            </div>
        </div>
    </div>

    <script>
        document.getElementById('search-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            const query = document.getElementById('query').value;
            const urlsText = document.getElementById('urls').value;
            const urls = urlsText.split('\\n').map(u => u.trim()).filter(u => u.length > 0);

            if (urls.length === 0) return;

            const form = document.getElementById('search-form');
            const loading = document.getElementById('loading');
            const resultsContainer = document.getElementById('results-container');
            const resultsList = document.getElementById('results-list');

            form.style.display = 'none';
            loading.style.display = 'block';
            resultsContainer.style.display = 'none';

            try {
                const response = await fetch('/search', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ query, urls, top_n: 5 })
                });

                const data = await response.json();
                resultsList.innerHTML = '';

                if (data.results && data.results.length > 0) {
                    data.results.forEach(item => {
                        const score = item.final_score.toFixed(3);
                        const snippet = item.snippet || 'No snippet generated';
                        const itemHtml = `
                            <div class="result-item">
                                <h4 class="result-title"><a href="${item.url}" target="_blank" style="color: #818cf8; text-decoration: none;">${item.title || item.url}</a></h4>
                                <div class="result-meta">
                                    <span><strong>Rank:</strong> ${item.rank}</span>
                                    <span><strong>Score:</strong> ${score}</span>
                                    <span><strong>Source:</strong> ${item.source}</span>
                                </div>
                                <div class="result-snippet">"${snippet}"</div>
                            </div>
                        `;
                        resultsList.insertAdjacentHTML('beforeend', itemHtml);
                    });
                } else {
                    resultsList.innerHTML = '<p style="color: var(--text-secondary);">No relevant matches found.</p>';
                }
                resultsContainer.style.display = 'block';
            } catch (err) {
                alert('Error performing search: ' + err.message);
            } finally {
                loading.style.display = 'none';
                form.style.display = 'block';
            }
        });
    </script>
</body>
</html>"""


@router.post(
    "/search",
    response_model=SearchResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    summary="Search & rank articles",
    description=(
        "Scrape the supplied URLs, then run the multi-stage retrieval pipeline "
        "(BM25 → Bi-Encoder → Cross-Encoder → weighted fusion) to return the "
        "top-N most relevant articles for the given query."
    ),
)
async def search(request: SearchRequest) -> SearchResponse:
    """Execute a single-query search against a URL set."""
    try:
        service = get_service()
        logger.info(
            "search_request_received",
            query=request.query,
            num_urls=len(request.urls),
            top_n=request.top_n,
        )
        response: SearchResponse = await service.search(request)
        logger.info(
            "search_request_completed",
            query=request.query,
            num_results=len(response.results),
        )
        return response
    except ValueError as exc:
        logger.warning("search_validation_error", error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("search_request_failed", error=str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="Internal server error",
                detail=str(exc),
            ).model_dump(),
        )


@router.post(
    "/batch-search",
    response_model=BatchSearchResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    summary="Batch search & rank articles",
    description=(
        "Scrape the supplied URLs **once**, then run the retrieval pipeline "
        "independently for each query. This is significantly faster than "
        "issuing multiple single-search requests when the URL set is shared."
    ),
)
async def batch_search(request: BatchSearchRequest) -> BatchSearchResponse:
    """Execute a multi-query batch search against a shared URL set."""
    try:
        service = get_service()
        logger.info(
            "batch_search_request_received",
            num_queries=len(request.queries),
            num_urls=len(request.urls),
            top_n=request.top_n,
        )
        response: BatchSearchResponse = await service.batch_search(request)
        logger.info(
            "batch_search_request_completed",
            num_queries=len(request.queries),
            total_time=response.total_processing_time,
        )
        return response
    except ValueError as exc:
        logger.warning("batch_search_validation_error", error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(
            "batch_search_request_failed", error=str(exc), exc_info=True
        )
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="Internal server error",
                detail=str(exc),
            ).model_dump(),
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns application health status and model loading state.",
)
async def health() -> HealthResponse:
    """Liveness / readiness probe."""
    settings = None
    try:
        service = get_service()
        settings = service.settings
    except RuntimeError:
        pass

    return HealthResponse(
        status="ok" if ModelManager.is_loaded() else "degraded",
        models_loaded=ModelManager.is_loaded(),
        version=settings.app_version if settings else "unknown",
        bi_encoder_model=(
            settings.bi_encoder_model if settings else ""
        ),
        cross_encoder_model=(
            settings.cross_encoder_model if settings else ""
        ),
    )
