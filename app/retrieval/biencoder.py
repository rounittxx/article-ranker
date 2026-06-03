"""Bi-encoder semantic retrieval using Sentence Transformers."""

from __future__ import annotations

import numpy as np

from app.config.settings import Settings
from app.models.manager import ModelManager
from app.schemas.models import ArticleData
from app.utils.logging import get_logger

logger = get_logger(__name__)

# BGE models expect a task-specific query prefix for best retrieval quality.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BiEncoderRetriever:
    """Retrieve articles by cosine similarity of bi-encoder embeddings."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    # ── Public API ───────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        articles: list[ArticleData],
        candidate_indices: list[int],
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """Re-score *candidate_indices* from *articles* against *query*.

        Parameters
        ----------
        query:
            The user's search query.
        articles:
            Full list of extracted articles.
        candidate_indices:
            Subset of article indices (e.g. from BM25) to evaluate.
        top_k:
            Number of results to return.  Defaults to ``settings.bi_encoder_top_k``.

        Returns
        -------
        list[tuple[int, float]]
            ``(article_index, cosine_similarity)`` sorted descending.
        """
        if not candidate_indices:
            return []

        top_k = top_k or self._settings.bi_encoder_top_k
        model = ModelManager.get_bi_encoder()

        # Prepare query — add BGE prefix when applicable
        model_name = self._settings.bi_encoder_model.lower()
        effective_query = (
            f"{_BGE_QUERY_PREFIX}{query}" if "bge" in model_name else query
        )

        # Truncate article texts to ~512 tokens worth of content
        candidate_texts: list[str] = [
            self._truncate_to_tokens(articles[idx].content, max_tokens=512)
            for idx in candidate_indices
        ]

        # Encode query and documents
        query_embedding = model.encode(
            [effective_query],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )  # shape: (1, dim)

        doc_embeddings = model.encode(
            candidate_texts,
            batch_size=self._settings.bi_encoder_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )  # shape: (n, dim)

        # Cosine similarity via dot product (embeddings are L2-normalised)
        similarities: np.ndarray = np.dot(doc_embeddings, query_embedding.T).flatten()

        # Map back to original article indices
        indexed_scores: list[tuple[int, float]] = [
            (candidate_indices[i], float(similarities[i]))
            for i in range(len(candidate_indices))
        ]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        results = indexed_scores[:top_k]
        logger.info(
            "bi_encoder_retrieval",
            candidates=len(candidate_indices),
            top_k=top_k,
            top_score=round(results[0][1], 4) if results else 0.0,
        )
        return results

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _truncate_to_tokens(text: str, max_tokens: int = 512) -> str:
        """Truncate *text* to approximately *max_tokens* words.

        Uses a simple whitespace split as a token proxy — accurate enough for
        most English text and much cheaper than running a real tokeniser.
        """
        words = text.split()
        if len(words) <= max_tokens:
            return text
        return " ".join(words[:max_tokens])
