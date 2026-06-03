"""BM25-based sparse retrieval using the rank_bm25 library."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.config.settings import Settings
from app.schemas.models import ArticleData
from app.utils.logging import get_logger

logger = get_logger(__name__)


class BM25Retriever:
    """Retrieve articles using Okapi BM25 scoring over tokenised content."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    # ── Public API ───────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        articles: list[ArticleData],
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """Score all *articles* against *query* and return top-k ``(index, score)`` pairs.

        Parameters
        ----------
        query:
            The user's search query.
        articles:
            Full list of extracted articles.
        top_k:
            Number of results to return.  Defaults to ``settings.bm25_top_k``.

        Returns
        -------
        list[tuple[int, float]]
            ``(article_index, bm25_score)`` sorted descending by score.
        """
        if not articles:
            return []

        top_k = top_k or self._settings.bm25_top_k

        # Tokenise corpus and query
        corpus_tokens: list[list[str]] = [
            self._tokenize(article.content) for article in articles
        ]
        query_tokens = self._tokenize(query)

        if not query_tokens:
            logger.warning("empty_query_after_tokenization")
            return []

        # Build BM25 index and score
        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(query_tokens)

        # Pair indices with scores and sort descending
        indexed_scores: list[tuple[int, float]] = [
            (idx, float(score)) for idx, score in enumerate(scores)
        ]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        results = indexed_scores[:top_k]
        logger.info(
            "bm25_retrieval",
            query_tokens=len(query_tokens),
            corpus_size=len(articles),
            top_k=top_k,
            top_score=round(results[0][1], 4) if results else 0.0,
        )
        return results

    # ── Tokenisation ─────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase, strip non-alphanumeric characters, and split on whitespace.

        Returns a list of cleaned tokens suitable for BM25 indexing.
        """
        text = text.lower()
        # Replace non-alphanumeric chars (except spaces) with spaces
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        # Collapse whitespace and split
        tokens = text.split()
        # Filter very short tokens (likely noise)
        return [t for t in tokens if len(t) > 1]
