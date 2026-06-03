"""Unit tests for RankingEngine."""

from __future__ import annotations

import pytest

from app.retrieval.ranking import RankingEngine
from app.schemas.models import ArticleData, RankedArticle


class TestRankingEngine:
    """Tests for the weighted score-fusion ranking stage."""

    def test_compute_final_ranking(self, settings, sample_articles):
        engine = RankingEngine(settings)

        bm25 = [(0, 5.0), (1, 3.0), (2, 1.0)]
        bi_enc = [(0, 0.9), (1, 0.5), (2, 0.3)]
        ce = [(0, 0.95), (1, 0.6), (2, 0.2)]

        results = engine.compute_final_ranking(
            sample_articles, bm25, bi_enc, ce, top_n=3
        )

        assert len(results) == 3
        assert all(isinstance(r, RankedArticle) for r in results)
        # Article 0 should rank first (highest in all stages)
        assert results[0].url == sample_articles[0].url
        assert results[0].rank == 1

    def test_ranking_weights_applied(self, settings, sample_articles):
        """Verify the weighted formula is correct."""
        engine = RankingEngine(settings)

        # Craft scores so that article 1 wins on CE (weight 0.40) despite
        # losing on BM25 (weight 0.25).
        bm25 = [(0, 10.0), (1, 1.0)]  # Article 0 dominates BM25
        bi_enc = [(0, 0.1), (1, 0.9)]  # Article 1 dominates bi-encoder
        ce = [(0, 0.1), (1, 0.95)]  # Article 1 dominates CE

        results = engine.compute_final_ranking(
            sample_articles, bm25, bi_enc, ce, top_n=2
        )

        # Article 1 should win because bi_encoder(0.35) + ce(0.40) > bm25(0.25)
        assert results[0].url == sample_articles[1].url

    def test_normalize_scores(self, settings):
        engine = RankingEngine(settings)

        scores = [(0, 1.0), (1, 3.0), (2, 5.0)]
        normalised = engine._normalize_scores(scores)

        assert normalised[0] == pytest.approx(0.0)
        assert normalised[1] == pytest.approx(0.5)
        assert normalised[2] == pytest.approx(1.0)

    def test_normalize_scores_identical(self, settings):
        """All identical scores should normalise to 1.0."""
        engine = RankingEngine(settings)
        scores = [(0, 3.0), (1, 3.0), (2, 3.0)]
        normalised = engine._normalize_scores(scores)

        assert all(v == 1.0 for v in normalised.values())

    def test_normalize_scores_single(self, settings):
        engine = RankingEngine(settings)
        normalised = engine._normalize_scores([(0, 42.0)])
        assert normalised[0] == 1.0

    def test_normalize_scores_empty(self, settings):
        engine = RankingEngine(settings)
        assert engine._normalize_scores([]) == {}

    def test_empty_results(self, settings):
        engine = RankingEngine(settings)
        results = engine.compute_final_ranking([], [], [], [])
        assert results == []

    def test_single_result(self, settings, sample_articles):
        engine = RankingEngine(settings)

        bm25 = [(2, 1.0)]
        bi_enc = [(2, 0.8)]
        ce = [(2, 0.9)]

        results = engine.compute_final_ranking(
            sample_articles, bm25, bi_enc, ce, top_n=5
        )

        assert len(results) == 1
        assert results[0].rank == 1
        assert results[0].url == sample_articles[2].url
        # Single score normalises to 1.0 in each stage
        assert results[0].final_score == pytest.approx(1.0, abs=0.01)

    def test_top_n_limiting(self, settings, sample_articles):
        engine = RankingEngine(settings)

        bm25 = [(i, float(5 - i)) for i in range(5)]
        bi_enc = [(i, float(5 - i) / 5) for i in range(5)]
        ce = [(i, float(5 - i) / 5) for i in range(5)]

        results = engine.compute_final_ranking(
            sample_articles, bm25, bi_enc, ce, top_n=2
        )

        assert len(results) == 2

    def test_snippet_generation(self, settings, sample_articles):
        engine = RankingEngine(settings)

        bm25 = [(0, 1.0)]
        bi_enc = [(0, 0.9)]
        ce = [(0, 0.95)]

        results = engine.compute_final_ranking(
            sample_articles, bm25, bi_enc, ce
        )

        assert results[0].snippet is not None
        assert len(results[0].snippet) > 0

    def test_ranks_are_sequential(self, settings, sample_articles):
        engine = RankingEngine(settings)

        bm25 = [(i, float(5 - i)) for i in range(5)]
        bi_enc = [(i, float(5 - i) / 5) for i in range(5)]
        ce = [(i, float(5 - i) / 5) for i in range(5)]

        results = engine.compute_final_ranking(
            sample_articles, bm25, bi_enc, ce, top_n=5
        )

        ranks = [r.rank for r in results]
        assert ranks == [1, 2, 3, 4, 5]
