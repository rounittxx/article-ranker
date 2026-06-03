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
from fastapi.responses import JSONResponse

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
