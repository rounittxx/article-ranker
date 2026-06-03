"""Processing & timing metrics for a single search request."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator

from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ProcessingMetrics:
    """Accumulates counters and wall-clock timings across pipeline stages."""

    # Counters
    total_urls: int = 0
    successful_extractions: int = 0
    failed_extractions: int = 0
    bm25_candidates: int = 0
    bi_encoder_candidates: int = 0
    cross_encoder_candidates: int = 0
    final_results: int = 0

    # Timings (stage → elapsed seconds)
    timings: dict[str, float] = field(default_factory=dict)
    _active_timers: dict[str, float] = field(default_factory=dict)

    # ── Timer helpers ────────────────────────────────────────────────────

    def start_timer(self, name: str) -> None:
        self._active_timers[name] = time.perf_counter()

    def stop_timer(self, name: str) -> float:
        if name not in self._active_timers:
            return 0.0
        elapsed = time.perf_counter() - self._active_timers.pop(name)
        self.timings[name] = elapsed
        return elapsed

    @contextmanager
    def timer(self, name: str) -> Generator[None, None, None]:
        """Context-manager that records wall-clock time for a named stage."""
        self.start_timer(name)
        try:
            yield
        finally:
            elapsed = self.stop_timer(name)
            logger.info("stage_completed", stage=name, elapsed_s=round(elapsed, 3))

    # ── Reporting ────────────────────────────────────────────────────────

    def get_timing_summary(self) -> dict[str, float]:
        return {k: round(v, 3) for k, v in self.timings.items()}

    def log_summary(self) -> None:
        logger.info(
            "request_metrics",
            total_urls=self.total_urls,
            successful=self.successful_extractions,
            failed=self.failed_extractions,
            bm25_candidates=self.bm25_candidates,
            bi_encoder_candidates=self.bi_encoder_candidates,
            final_results=self.final_results,
            timings=self.get_timing_summary(),
        )
