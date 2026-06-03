"""Pydantic models for all request / response payloads and internal data structures."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ── Request Models ───────────────────────────────────────────────────────────


class SearchRequest(BaseModel):
    """Single search request: one query against a set of URLs."""

    query: str = Field(..., min_length=1, max_length=1000, description="Search query text")
    urls: list[str] = Field(
        ..., min_length=1, max_length=1000, description="Article URLs to search (1–1000)"
    )
    top_n: int = Field(default=10, ge=1, le=100, description="Number of top results to return")
    enable_chunking: bool = Field(
        default=False, description="Split long articles into chunks before ranking"
    )
    chunk_size: int = Field(default=400, ge=100, le=1000, description="Chunk size in tokens")

    @field_validator("urls")
    @classmethod
    def deduplicate_urls(cls, v: list[str]) -> list[str]:
        """Remove duplicates while preserving order."""
        seen: set[str] = set()
        unique: list[str] = []
        for url in v:
            url = url.strip()
            if url and url not in seen:
                seen.add(url)
                unique.append(url)
        return unique


class BatchSearchRequest(BaseModel):
    """Batch search: multiple queries against the same URL set."""

    queries: list[str] = Field(
        ..., min_length=1, max_length=50, description="List of search queries"
    )
    urls: list[str] = Field(
        ..., min_length=1, max_length=1000, description="Shared article URL set"
    )
    top_n: int = Field(default=10, ge=1, le=100)
    enable_chunking: bool = False
    chunk_size: int = Field(default=400, ge=100, le=1000)

    @field_validator("urls")
    @classmethod
    def deduplicate_urls(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for url in v:
            url = url.strip()
            if url and url not in seen:
                seen.add(url)
                unique.append(url)
        return unique


# ── Internal Data Models ─────────────────────────────────────────────────────


class ArticleData(BaseModel):
    """Extracted and cleaned article content."""

    url: str
    title: Optional[str] = None
    content: str
    published_date: Optional[str] = None
    source_domain: str
    extraction_method: str  # "trafilatura" | "newspaper" | "beautifulsoup"
    word_count: int = 0


class ArticleChunk(BaseModel):
    """A token-bounded chunk of an article for fine-grained retrieval."""

    article_index: int
    chunk_index: int
    content: str
    token_count: int


# ── Response Models ──────────────────────────────────────────────────────────


class RankedArticle(BaseModel):
    """A single ranked result."""

    rank: int
    title: Optional[str] = None
    url: str
    source: str
    published_date: Optional[str] = None
    bm25_score: float = Field(default=0.0, description="Normalised BM25 score")
    bi_encoder_score: float = Field(default=0.0, description="Normalised bi-encoder cosine score")
    cross_encoder_score: float = Field(default=0.0, description="Normalised cross-encoder score")
    final_score: float = Field(default=0.0, description="Weighted composite score")
    snippet: Optional[str] = Field(default=None, description="Relevant text snippet")


class SearchResponse(BaseModel):
    """Response for a single search query."""

    query: str
    total_urls: int
    successful_extractions: int
    results: list[RankedArticle]
    processing_time: dict[str, float] = Field(
        default_factory=dict,
        description="Timing breakdown by stage (scraping, bm25, bi_encoder, cross_encoder, total)",
    )


class BatchSearchResponse(BaseModel):
    """Response for a batch search."""

    results: list[SearchResponse]
    total_processing_time: float


class HealthResponse(BaseModel):
    """Health-check payload."""

    status: str = "ok"
    models_loaded: bool = False
    version: str = "1.0.0"
    bi_encoder_model: str = ""
    cross_encoder_model: str = ""


class ErrorResponse(BaseModel):
    """Standardised error payload."""

    error: str
    detail: Optional[str] = None
