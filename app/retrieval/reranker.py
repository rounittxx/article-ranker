"""Cross-encoder reranker for fine-grained relevance scoring."""

from __future__ import annotations

from app.config.settings import Settings
from app.models.manager import ModelManager
from app.schemas.models import ArticleData
from app.utils.logging import get_logger

logger = get_logger(__name__)

# Hard character limit to keep inputs within the cross-encoder's max_length.
_CONTENT_CHAR_LIMIT = 2000


class CrossEncoderReranker:
    """Rerank candidate articles using a cross-encoder relevance model."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    # ── Public API ───────────────────────────────────────────────────────

    def rerank(
        self,
        query: str,
        articles: list[ArticleData],
        candidate_indices: list[int],
    ) -> list[tuple[int, float]]:
        """Score every candidate with the cross-encoder and return all, sorted.

        Parameters
        ----------
        query:
            The user's search query.
        articles:
            Full list of extracted articles.
        candidate_indices:
            Subset of article indices to rerank.

        Returns
        -------
        list[tuple[int, float]]
            **All** candidates as ``(article_index, relevance_score)`` sorted
            descending by score.
        """
        if not candidate_indices:
            return []

        model = ModelManager.get_cross_encoder()

        # Build (query, document) pairs with truncated content
        pairs: list[list[str]] = [
            [query, articles[idx].content[:_CONTENT_CHAR_LIMIT]]
            for idx in candidate_indices
        ]

        # Predict relevance scores
        scores = model.predict(pairs)

        # Map back to original article indices
        indexed_scores: list[tuple[int, float]] = [
            (candidate_indices[i], float(scores[i]))
            for i in range(len(candidate_indices))
        ]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        logger.info(
            "cross_encoder_rerank",
            candidates=len(candidate_indices),
            top_score=round(indexed_scores[0][1], 4) if indexed_scores else 0.0,
            bottom_score=round(indexed_scores[-1][1], 4) if indexed_scores else 0.0,
        )
        return indexed_scores
