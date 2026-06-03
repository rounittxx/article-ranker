"""Article chunking utilities for fine-grained retrieval of long documents."""

from __future__ import annotations

import re

from app.schemas.models import ArticleChunk, ArticleData
from app.utils.logging import get_logger

logger = get_logger(__name__)


class ArticleChunker:
    """
    Splits articles into overlapping, sentence-aware chunks.

    Chunking improves retrieval precision for long-form content by ensuring
    that the scoring models see focused passages rather than entire documents.
    """

    def __init__(self, chunk_size: int = 400, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough word-count proxy for token count (≈ 1 word ≈ 1.3 tokens)."""
        return len(text.split())

    @staticmethod
    def _split_into_sentences(text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    # ── Core logic ────────────────────────────────────────────────────────

    def chunk_text(self, text: str) -> list[str]:
        """Return a list of text chunks respecting sentence boundaries."""
        sentences = self._split_into_sentences(text)
        if not sentences:
            return [text] if text.strip() else []

        chunks: list[str] = []
        current_chunk: list[str] = []
        current_size = 0

        for sentence in sentences:
            sentence_size = self._estimate_tokens(sentence)

            if current_size + sentence_size > self.chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))

                # Build overlap from the tail of the current chunk
                overlap_sentences: list[str] = []
                overlap_size = 0
                for s in reversed(current_chunk):
                    s_size = self._estimate_tokens(s)
                    if overlap_size + s_size > self.overlap:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_size += s_size

                current_chunk = overlap_sentences
                current_size = overlap_size

            current_chunk.append(sentence)
            current_size += sentence_size

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def chunk_article(self, article_index: int, article: ArticleData) -> list[ArticleChunk]:
        """Chunk a single article into ``ArticleChunk`` objects."""
        token_est = self._estimate_tokens(article.content)

        if token_est <= self.chunk_size:
            return [
                ArticleChunk(
                    article_index=article_index,
                    chunk_index=0,
                    content=article.content,
                    token_count=token_est,
                )
            ]

        return [
            ArticleChunk(
                article_index=article_index,
                chunk_index=i,
                content=chunk,
                token_count=self._estimate_tokens(chunk),
            )
            for i, chunk in enumerate(self.chunk_text(article.content))
        ]

    def chunk_articles(
        self, articles: list[ArticleData]
    ) -> tuple[list[ArticleChunk], dict[int, list[int]]]:
        """
        Chunk every article in *articles*.

        Returns
        -------
        chunks
            Flat list of all chunks across all articles.
        article_to_chunks
            Mapping ``article_index → [chunk_indices]`` into the flat list.
        """
        all_chunks: list[ArticleChunk] = []
        article_to_chunks: dict[int, list[int]] = {}

        for idx, article in enumerate(articles):
            article_chunks = self.chunk_article(idx, article)
            start = len(all_chunks)
            article_to_chunks[idx] = list(range(start, start + len(article_chunks)))
            all_chunks.extend(article_chunks)

        logger.info(
            "chunking_complete",
            articles=len(articles),
            chunks=len(all_chunks),
            avg_per_article=round(len(all_chunks) / max(len(articles), 1), 1),
        )
        return all_chunks, article_to_chunks
