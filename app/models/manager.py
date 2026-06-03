"""
Singleton manager for ML models.

Models are loaded once at application startup and shared across all requests
to avoid repeated initialisation overhead (~200 MB total for both models).
"""

from __future__ import annotations

from typing import Optional

from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config.settings import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class ModelManager:
    """Load, cache, and serve the bi-encoder and cross-encoder models."""

    _bi_encoder: Optional[SentenceTransformer] = None
    _cross_encoder: Optional[CrossEncoder] = None
    _settings: Optional[Settings] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────

    @classmethod
    def initialize(cls, settings: Settings) -> None:
        """Load all models.  Call once at application startup."""
        cls._settings = settings
        logger.info(
            "loading_models",
            bi_encoder=settings.bi_encoder_model,
            cross_encoder=settings.cross_encoder_model,
        )
        cls._load_bi_encoder(settings)
        cls._load_cross_encoder(settings)
        logger.info("models_loaded")

    @classmethod
    def _load_bi_encoder(cls, settings: Settings) -> None:
        logger.info("loading_bi_encoder", model=settings.bi_encoder_model)
        cls._bi_encoder = SentenceTransformer(
            settings.bi_encoder_model,
            cache_folder=settings.models_cache_dir,
        )
        logger.info("bi_encoder_ready", model=settings.bi_encoder_model)

    @classmethod
    def _load_cross_encoder(cls, settings: Settings) -> None:
        logger.info("loading_cross_encoder", model=settings.cross_encoder_model)
        cls._cross_encoder = CrossEncoder(
            settings.cross_encoder_model,
            max_length=512,
        )
        logger.info("cross_encoder_ready", model=settings.cross_encoder_model)

    # ── Accessors ─────────────────────────────────────────────────────────

    @classmethod
    def get_bi_encoder(cls) -> SentenceTransformer:
        if cls._bi_encoder is None:
            raise RuntimeError("Bi-encoder not loaded — call ModelManager.initialize() first.")
        return cls._bi_encoder

    @classmethod
    def get_cross_encoder(cls) -> CrossEncoder:
        if cls._cross_encoder is None:
            raise RuntimeError("Cross-encoder not loaded — call ModelManager.initialize() first.")
        return cls._cross_encoder

    @classmethod
    def is_loaded(cls) -> bool:
        return cls._bi_encoder is not None and cls._cross_encoder is not None

    @classmethod
    def cleanup(cls) -> None:
        cls._bi_encoder = None
        cls._cross_encoder = None
        logger.info("models_released")
