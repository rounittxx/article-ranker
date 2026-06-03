"""
FastAPI application entry-point for the Article Retrieval & Ranking System.

Lifecycle
---------
- **Startup**: load settings, configure structured logging, initialise ML
  models via ``ModelManager``, create the ``SearchService``, and bind it to the
  API router.
- **Shutdown**: release model references so memory can be reclaimed.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import init_router, router
from app.config.settings import Settings
from app.models.manager import ModelManager
from app.services.search import SearchService
from app.utils.logging import get_logger, setup_logging


# ── Lifespan ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup ➜ yield ➜ shutdown."""
    # ── Startup ──────────────────────────────────────────────────────────
    settings = Settings()

    setup_logging(settings.log_level, settings.debug)
    logger = get_logger("startup")
    logger.info(
        "starting_application",
        version=settings.app_version,
        debug=settings.debug,
    )

    ModelManager.initialize(settings)

    service = SearchService(settings)
    init_router(service)

    # Stash settings on the app so middleware / deps can access them.
    app.state.settings = settings

    logger.info("application_ready", host=settings.host, port=settings.port)

    yield

    # ── Shutdown ─────────────────────────────────────────────────────────
    ModelManager.cleanup()
    logger = get_logger("shutdown")
    logger.info("application_shutdown")


# ── Application factory ─────────────────────────────────────────────────────

app = FastAPI(
    title="Article Retrieval & Ranking System",
    description=(
        "A multi-stage retrieval pipeline that scrapes web articles and ranks "
        "them by relevance using BM25, bi-encoder semantic search, and "
        "cross-encoder reranking with weighted score fusion."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── Middleware ───────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ───────────────────────────────────────────────────────────────────

app.include_router(router)

# ── Exception handlers ───────────────────────────────────────────────────────

_exc_logger = get_logger("exception_handler")


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    """Map ``ValueError`` to a 400 Bad Request with a structured payload."""
    _exc_logger.warning("value_error", path=str(request.url), error=str(exc))
    return JSONResponse(
        status_code=400,
        content={"error": str(exc)},
    )


@app.exception_handler(Exception)
async def general_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Catch-all handler — returns a 500 with minimal detail."""
    _exc_logger.error(
        "unhandled_exception",
        path=str(request.url),
        error=str(exc),
        exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )
