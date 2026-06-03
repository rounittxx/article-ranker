"""Concurrent article scraper with multi-strategy content extraction.

Extraction priority:
1. **trafilatura** — best quality for most news / blog sites.
2. **newspaper4k** — good fallback with date extraction.
3. **BeautifulSoup** — last-resort plain-text extraction.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Optional
from urllib.parse import urlparse

import httpx
import trafilatura
from bs4 import BeautifulSoup
from newspaper import Article as NewspaperArticle

from app.config.settings import Settings
from app.schemas.models import ArticleData
from app.utils.logging import get_logger

logger = get_logger(__name__)


class ArticleScraper:
    """Fetch and extract article content from a list of URLs concurrently."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    # ── Public API ───────────────────────────────────────────────────────

    async def scrape_urls(self, urls: list[str]) -> list[ArticleData]:
        """Fetch all *urls* concurrently and return successfully extracted articles.

        A semaphore limits concurrency to ``settings.max_concurrent_requests``.
        Individual fetch failures are logged but never propagate.
        """
        semaphore = asyncio.Semaphore(self._settings.max_concurrent_requests)
        timeout = httpx.Timeout(self._settings.request_timeout, connect=10.0)

        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": self._settings.user_agent},
        ) as client:
            tasks = [
                self._fetch_url(client, url, semaphore)
                for url in urls
            ]
            results = await asyncio.gather(*tasks)

        articles: list[ArticleData] = [r for r in results if r is not None]
        logger.info(
            "scraping_complete",
            total=len(urls),
            success=len(articles),
            failed=len(urls) - len(articles),
        )
        return articles

    # ── Fetch a single URL ───────────────────────────────────────────────

    async def _fetch_url(
        self,
        client: httpx.AsyncClient,
        url: str,
        semaphore: asyncio.Semaphore,
    ) -> Optional[ArticleData]:
        """Fetch *url* behind a *semaphore* and extract its content.

        Returns ``None`` on any failure so the caller never crashes.
        """
        async with semaphore:
            try:
                response = await client.get(url)
                response.raise_for_status()
                html = response.text
                if not html or not html.strip():
                    logger.warning("empty_response", url=url)
                    return None
                return self._extract_content(html, url)
            except httpx.TimeoutException:
                logger.warning("request_timeout", url=url)
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "http_error",
                    url=url,
                    status_code=exc.response.status_code,
                )
            except httpx.RequestError as exc:
                logger.warning("request_error", url=url, error=str(exc))
            except Exception as exc:  # noqa: BLE001
                logger.error("unexpected_fetch_error", url=url, error=str(exc))
            return None

    # ── Multi-strategy extraction ────────────────────────────────────────

    def _extract_content(self, html: str, url: str) -> Optional[ArticleData]:
        """Try trafilatura → newspaper4k → BeautifulSoup to pull article text.

        Returns ``None`` when every strategy fails or yields empty content.
        """
        domain = self._get_domain(url)

        # ── Strategy 1: trafilatura ──────────────────────────────────────
        try:
            extracted = trafilatura.bare_extraction(
                html,
                url=url,
                include_comments=False,
                include_tables=False,
            )
            if extracted and extracted.get("text"):
                content: str = extracted["text"]
                title = extracted.get("title")
                pub_date = extracted.get("date")
                return ArticleData(
                    url=url,
                    title=title,
                    content=content,
                    published_date=pub_date,
                    source_domain=domain,
                    extraction_method="trafilatura",
                    word_count=len(content.split()),
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("trafilatura_failed", url=url, error=str(exc))

        # ── Strategy 2: newspaper4k ──────────────────────────────────────
        try:
            article = NewspaperArticle(url)
            article.set_html(html)
            article.parse()
            if article.text and article.text.strip():
                content = article.text.strip()
                pub_date_str: Optional[str] = None
                if article.publish_date:
                    if isinstance(article.publish_date, datetime):
                        pub_date_str = article.publish_date.isoformat()
                    else:
                        pub_date_str = str(article.publish_date)
                return ArticleData(
                    url=url,
                    title=article.title or None,
                    content=content,
                    published_date=pub_date_str,
                    source_domain=domain,
                    extraction_method="newspaper",
                    word_count=len(content.split()),
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("newspaper_failed", url=url, error=str(exc))

        # ── Strategy 3: BeautifulSoup ────────────────────────────────────
        try:
            soup = BeautifulSoup(html, "html.parser")
            # Remove non-content elements
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()

            title_tag = soup.find("title")
            title_text = title_tag.get_text(strip=True) if title_tag else None

            # Prefer <article>, fall back to <body>, then full soup
            body = soup.find("article") or soup.find("body") or soup
            paragraphs = body.find_all("p")
            if paragraphs:
                content = "\n".join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))
            else:
                content = body.get_text(separator="\n", strip=True)

            if content and content.strip():
                content = content.strip()
                return ArticleData(
                    url=url,
                    title=title_text,
                    content=content,
                    published_date=None,
                    source_domain=domain,
                    extraction_method="beautifulsoup",
                    word_count=len(content.split()),
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("beautifulsoup_failed", url=url, error=str(exc))

        logger.warning("all_extraction_methods_failed", url=url)
        return None

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _get_domain(url: str) -> str:
        """Extract the domain (netloc) from *url*."""
        try:
            parsed = urlparse(url)
            return parsed.netloc or url
        except Exception:  # noqa: BLE001
            return url
