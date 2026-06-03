"""
Search orchestration service.

Coordinates the full retrieval pipeline:
  Scrape → BM25 → Bi-Encoder → Cross-Encoder → Final Ranking

The ``batch_search`` method scrapes URLs **once** and runs the retrieval
pipeline independently for each query against the shared article set.
"""

from __future__ import annotations

import time
from typing import List

from app.config.settings import Settings
from app.retrieval.biencoder import BiEncoderRetriever
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.ranking import RankingEngine
from app.retrieval.reranker import CrossEncoderReranker
from app.schemas.models import (
    ArticleData,
    BatchSearchRequest,
    BatchSearchResponse,
    RankedArticle,
    SearchRequest,
    SearchResponse,
)
from app.scraper.extractor import ArticleScraper
from app.utils.chunking import ArticleChunker
from app.utils.logging import get_logger
from app.utils.metrics import ProcessingMetrics

logger = get_logger(__name__)


class SearchService:
    """Main orchestrator for the article retrieval & ranking pipeline."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.scraper = ArticleScraper(settings)
        self.bm25 = BM25Retriever(settings)
        self.bi_encoder = BiEncoderRetriever(settings)
        self.cross_encoder = CrossEncoderReranker(settings)
        self.ranker = RankingEngine(settings)
        self.chunker = ArticleChunker(
            settings.default_chunk_size,
            settings.chunk_overlap,
        )
        logger.info("search_service_initialized")

    # ── Single search ────────────────────────────────────────────────────

    async def search(self, request: SearchRequest) -> SearchResponse:
        """Execute the full retrieval pipeline for a single query.

        Stages
        ------
        1. Scrape URLs into ``ArticleData`` objects.
        2. BM25 keyword retrieval to produce initial candidates.
        3. Bi-encoder semantic retrieval to refine candidates.
        4. Cross-encoder reranking for fine-grained relevance.
        5. Weighted score fusion to produce the final ranking.

        Parameters
        ----------
        request:
            A validated ``SearchRequest`` containing the query, URLs, and
            pipeline options.

        Returns
        -------
        SearchResponse
            Ranked results with per-stage timing metrics.
        """
        metrics = ProcessingMetrics()
        metrics.total_urls = len(request.urls)
        metrics.start_timer("total")

        # ── Stage 1: Scrape ──────────────────────────────────────────────
        with metrics.timer("scraping"):
            articles: List[ArticleData] = await self.scraper.scrape_urls(
                request.urls,
            )
        metrics.successful_extractions = len(articles)
        metrics.failed_extractions = metrics.total_urls - len(articles)

        if not articles:
            metrics.stop_timer("total")
            logger.warning(
                "no_articles_extracted",
                query=request.query,
                total_urls=metrics.total_urls,
            )
            return SearchResponse(
                query=request.query,
                total_urls=metrics.total_urls,
                successful_extractions=0,
                results=[],
                processing_time=metrics.get_timing_summary(),
            )

        # ── Delegate to the inner pipeline ───────────────────────────────
        results = self._run_retrieval_pipeline(
            query=request.query,
            articles=articles,
            top_n=request.top_n,
            metrics=metrics,
        )

        metrics.stop_timer("total")
        metrics.log_summary()

        return SearchResponse(
            query=request.query,
            total_urls=metrics.total_urls,
            successful_extractions=metrics.successful_extractions,
            results=results,
            processing_time=metrics.get_timing_summary(),
        )

    # ── Batch search ─────────────────────────────────────────────────────

    async def batch_search(
        self, request: BatchSearchRequest
    ) -> BatchSearchResponse:
        """Scrape URLs **once**, then run the pipeline for every query.

        This is the key optimisation over calling ``search()`` in a loop:
        expensive network I/O happens only once while the CPU-bound
        retrieval stages are repeated per query against the same corpus.

        Parameters
        ----------
        request:
            A validated ``BatchSearchRequest`` with multiple queries and a
            shared URL set.

        Returns
        -------
        BatchSearchResponse
            A list of ``SearchResponse`` objects — one per query — plus the
            wall-clock total processing time.
        """
        total_start = time.perf_counter()
        total_urls = len(request.urls)

        logger.info(
            "batch_search_started",
            num_queries=len(request.queries),
            num_urls=total_urls,
        )

        # ── Scrape once ──────────────────────────────────────────────────
        articles: List[ArticleData] = await self.scraper.scrape_urls(
            request.urls,
        )
        successful_extractions = len(articles)
        scrape_elapsed = time.perf_counter() - total_start

        if not articles:
            logger.warning("batch_no_articles_extracted", num_urls=total_urls)
            empty_results: List[SearchResponse] = [
                SearchResponse(
                    query=query,
                    total_urls=total_urls,
                    successful_extractions=0,
                    results=[],
                    processing_time={"scraping": round(scrape_elapsed, 3)},
                )
                for query in request.queries
            ]
            return BatchSearchResponse(
                results=empty_results,
                total_processing_time=round(
                    time.perf_counter() - total_start, 3
                ),
            )

        # ── Run pipeline per query ───────────────────────────────────────
        per_query_responses: List[SearchResponse] = []

        for query in request.queries:
            metrics = ProcessingMetrics()
            metrics.total_urls = total_urls
            metrics.successful_extractions = successful_extractions
            metrics.failed_extractions = total_urls - successful_extractions
            metrics.timings["scraping"] = round(scrape_elapsed, 3)
            metrics.start_timer("query_total")

            results = self._run_retrieval_pipeline(
                query=query,
                articles=articles,
                top_n=request.top_n,
                metrics=metrics,
            )

            metrics.stop_timer("query_total")
            metrics.log_summary()

            per_query_responses.append(
                SearchResponse(
                    query=query,
                    total_urls=total_urls,
                    successful_extractions=successful_extractions,
                    results=results,
                    processing_time=metrics.get_timing_summary(),
                )
            )

        total_elapsed = round(time.perf_counter() - total_start, 3)
        logger.info(
            "batch_search_completed",
            num_queries=len(request.queries),
            total_time=total_elapsed,
        )

        return BatchSearchResponse(
            results=per_query_responses,
            total_processing_time=total_elapsed,
        )

    # ── Private helpers ──────────────────────────────────────────────────

    def _run_retrieval_pipeline(
        self,
        query: str,
        articles: List[ArticleData],
        top_n: int,
        metrics: ProcessingMetrics,
    ) -> List[RankedArticle]:
        """Execute BM25 → Bi-Encoder → Cross-Encoder → Ranking.

        This is factored out so both ``search`` and ``batch_search`` can
        share the same retrieval logic without code duplication.

        Parameters
        ----------
        query:
            The search query string.
        articles:
            Pre-scraped article data.
        top_n:
            Maximum number of results to return.
        metrics:
            Metrics accumulator for timing and counters.

        Returns
        -------
        list[RankedArticle]
            Final ranked results.
        """
        # ── Stage 2: BM25 ────────────────────────────────────────────────
        with metrics.timer("bm25"):
            bm25_results = self.bm25.retrieve(query, articles)
        metrics.bm25_candidates = len(bm25_results)

        if not bm25_results:
            logger.info("no_bm25_matches", query=query)
            return []

        # ── Stage 3: Bi-Encoder ──────────────────────────────────────────
        candidate_indices: List[int] = [idx for idx, _ in bm25_results]
        with metrics.timer("bi_encoder"):
            bi_encoder_results = self.bi_encoder.retrieve(
                query, articles, candidate_indices
            )
        metrics.bi_encoder_candidates = len(bi_encoder_results)

        # ── Stage 4: Cross-Encoder ───────────────────────────────────────
        rerank_indices: List[int] = [idx for idx, _ in bi_encoder_results]
        with metrics.timer("cross_encoder"):
            cross_encoder_results = self.cross_encoder.rerank(
                query, articles, rerank_indices
            )
        metrics.cross_encoder_candidates = len(cross_encoder_results)

        # ── Stage 5: Final Ranking ───────────────────────────────────────
        with metrics.timer("ranking"):
            results: List[RankedArticle] = self.ranker.compute_final_ranking(
                articles,
                bm25_results,
                bi_encoder_results,
                cross_encoder_results,
                top_n=top_n,
            )
        metrics.final_results = len(results)

        return results
