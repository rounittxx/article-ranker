"""Application configuration using pydantic-settings with environment variable support."""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Central configuration for the Article Retrieval & Ranking System.

    All settings can be overridden via environment variables prefixed with ``RANKER_``.
    For example, ``RANKER_DEBUG=true`` sets ``debug = True``.
    """

    # ── Application ──────────────────────────────────────────────────────
    app_name: str = "Article Retrieval & Ranking System"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    # ── Scraping ─────────────────────────────────────────────────────────
    max_concurrent_requests: int = Field(default=50, ge=1, le=200)
    request_timeout: float = Field(default=15.0, ge=1.0, le=60.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    user_agent: str = "ArticleRanker/1.0 (Research Bot)"

    # ── BM25 ─────────────────────────────────────────────────────────────
    bm25_top_k: int = Field(default=50, ge=1)

    # ── Bi-Encoder ───────────────────────────────────────────────────────
    bi_encoder_model: str = "BAAI/bge-small-en-v1.5"
    bi_encoder_batch_size: int = Field(default=32, ge=1)
    bi_encoder_top_k: int = Field(default=10, ge=1)

    # ── Cross-Encoder / Reranker ─────────────────────────────────────────
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    cross_encoder_batch_size: int = Field(default=16, ge=1)

    # ── Ranking weights (should sum to 1.0) ──────────────────────────────
    bm25_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    bi_encoder_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    cross_encoder_weight: float = Field(default=0.40, ge=0.0, le=1.0)

    # ── Chunking ─────────────────────────────────────────────────────────
    enable_chunking: bool = False
    default_chunk_size: int = Field(default=400, ge=100, le=1000)
    chunk_overlap: int = Field(default=50, ge=0, le=200)

    # ── Model cache ──────────────────────────────────────────────────────
    models_cache_dir: str = "./models_cache"

    # ── Server ───────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1

    model_config = {
        "env_file": ".env",
        "env_prefix": "RANKER_",
        "case_sensitive": False,
    }
