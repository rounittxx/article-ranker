"""Final ranking engine — weighted fusion of BM25, bi-encoder, and cross-encoder scores."""

from __future__ import annotations

from app.config.settings import Settings
from app.schemas.models import ArticleData, RankedArticle
from app.utils.logging import get_logger

logger = get_logger(__name__)

# Default snippet length (characters).
_SNIPPET_LENGTH = 200


class RankingEngine:
    """Combine normalised stage scores into a single final ranking."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    # ── Public API ───────────────────────────────────────────────────────

    def compute_final_ranking(
        self,
        articles: list[ArticleData],
        bm25_results: list[tuple[int, float]],
        bi_encoder_results: list[tuple[int, float]],
        cross_encoder_results: list[tuple[int, float]],
        top_n: int = 10,
    ) -> list[RankedArticle]:
        """Fuse scores from the three retrieval stages and return top-N articles.

        Each score set is independently min-max normalised to ``[0, 1]``, then
        combined using the configured weights::

            final = w_bm25 * bm25_norm + w_bi * bi_norm + w_ce * ce_norm

        Parameters
        ----------
        articles:
            Full list of extracted articles.
        bm25_results, bi_encoder_results, cross_encoder_results:
            ``(article_index, raw_score)`` lists from each stage.
        top_n:
            Number of ranked results to return.

        Returns
        -------
        list[RankedArticle]
            Sorted descending by ``final_score``.
        """
        if not articles:
            return []

        # Normalise each score set
        bm25_norm = self._normalize_scores(bm25_results)
        bi_norm = self._normalize_scores(bi_encoder_results)
        ce_norm = self._normalize_scores(cross_encoder_results)

        # Collect every article index that appears in *any* stage
        all_indices: set[int] = set(bm25_norm) | set(bi_norm) | set(ce_norm)

        if not all_indices:
            return []

        # Compute weighted final score
        w_bm25 = self._settings.bm25_weight
        w_bi = self._settings.bi_encoder_weight
        w_ce = self._settings.cross_encoder_weight

        scored: list[tuple[int, float, float, float, float]] = []
        for idx in all_indices:
            bm25_s = bm25_norm.get(idx, 0.0)
            bi_s = bi_norm.get(idx, 0.0)
            ce_s = ce_norm.get(idx, 0.0)
            final = w_bm25 * bm25_s + w_bi * bi_s + w_ce * ce_s
            scored.append((idx, final, bm25_s, bi_s, ce_s))

        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[:top_n]

        # Build response objects
        ranked: list[RankedArticle] = []
        for rank, (idx, final, bm25_s, bi_s, ce_s) in enumerate(scored, start=1):
            article = articles[idx]
            snippet = article.content[:_SNIPPET_LENGTH].strip()
            if len(article.content) > _SNIPPET_LENGTH:
                snippet += "…"

            ranked.append(
                RankedArticle(
                    rank=rank,
                    title=article.title,
                    url=article.url,
                    source=article.source_domain,
                    published_date=article.published_date,
                    bm25_score=round(bm25_s, 4),
                    bi_encoder_score=round(bi_s, 4),
                    cross_encoder_score=round(ce_s, 4),
                    final_score=round(final, 4),
                    snippet=snippet,
                )
            )

        logger.info(
            "final_ranking",
            candidates=len(all_indices),
            returned=len(ranked),
            top_score=ranked[0].final_score if ranked else 0.0,
        )
        return ranked

    # ── Score normalisation ──────────────────────────────────────────────

    @staticmethod
    def _normalize_scores(scores: list[tuple[int, float]]) -> dict[int, float]:
        """Min-max normalise a list of ``(index, score)`` to ``[0, 1]``.

        Returns a dict mapping ``article_index → normalised_score``.
        Handles edge cases:
        - Empty list → empty dict.
        - Single item → normalised to ``1.0``.
        - All identical scores → all normalised to ``1.0``.
        """
        if not scores:
            return {}

        values = [s for _, s in scores]
        min_val = min(values)
        max_val = max(values)
        span = max_val - min_val

        if span == 0.0:
            # All scores identical (or single element) — map to 1.0
            return {idx: 1.0 for idx, _ in scores}

        return {idx: (score - min_val) / span for idx, score in scores}
