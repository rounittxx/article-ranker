"""Shared fixtures for all test modules."""

from __future__ import annotations

import pytest

from app.config.settings import Settings
from app.schemas.models import ArticleData


@pytest.fixture
def settings() -> Settings:
    """Return a ``Settings`` instance tuned for fast, offline tests."""
    return Settings(
        debug=True,
        log_level="DEBUG",
        max_concurrent_requests=5,
        request_timeout=2.0,
        max_retries=0,
        bm25_top_k=10,
        bi_encoder_model="BAAI/bge-small-en-v1.5",
        bi_encoder_batch_size=4,
        bi_encoder_top_k=5,
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        cross_encoder_batch_size=4,
        bm25_weight=0.25,
        bi_encoder_weight=0.35,
        cross_encoder_weight=0.40,
        default_chunk_size=100,
        chunk_overlap=20,
        models_cache_dir="/tmp/test_models_cache",
    )


@pytest.fixture
def sample_articles() -> list[ArticleData]:
    """Five realistic articles spanning different topics."""
    return [
        ArticleData(
            url="https://example.com/ai-regulation",
            title="AI Regulations in Europe: A Comprehensive Overview",
            content=(
                "The European Union has been at the forefront of artificial intelligence "
                "regulation with the AI Act. This landmark legislation establishes a "
                "risk-based framework for AI systems, categorizing them into minimal, "
                "limited, high, and unacceptable risk levels. High-risk AI systems used "
                "in critical infrastructure, education, and law enforcement face strict "
                "requirements including transparency, human oversight, and robustness. "
                "The regulation aims to foster innovation while protecting fundamental "
                "rights across all member states."
            ),
            published_date="2024-06-15",
            source_domain="example.com",
            extraction_method="trafilatura",
            word_count=83,
        ),
        ArticleData(
            url="https://example.com/climate-change",
            title="Climate Change and Rising Sea Levels",
            content=(
                "Global warming continues to accelerate the melting of polar ice caps "
                "and glaciers, contributing to a significant rise in sea levels worldwide. "
                "Scientists project that sea levels could rise by up to one meter by 2100 "
                "under high-emission scenarios. Coastal cities face increasing flood risks, "
                "and small island nations may become uninhabitable. International climate "
                "agreements such as the Paris Accord aim to limit temperature increases "
                "to 1.5 degrees Celsius above pre-industrial levels."
            ),
            published_date="2024-05-20",
            source_domain="example.com",
            extraction_method="trafilatura",
            word_count=80,
        ),
        ArticleData(
            url="https://example.com/stock-market",
            title="Stock Market Trends and Investment Strategies",
            content=(
                "The stock market experienced significant volatility in 2024 driven by "
                "interest rate changes, geopolitical tensions, and the rapid growth of "
                "technology companies. Investors are increasingly turning to diversified "
                "portfolios that include equities, bonds, and alternative assets such as "
                "real estate and commodities. Exchange-traded funds continue to gain "
                "popularity as a low-cost investment vehicle for both institutional and "
                "retail investors seeking broad market exposure."
            ),
            published_date="2024-07-01",
            source_domain="example.com",
            extraction_method="newspaper",
            word_count=72,
        ),
        ArticleData(
            url="https://example.com/health-research",
            title="Breakthroughs in Cancer Treatment Research",
            content=(
                "Researchers have made significant breakthroughs in immunotherapy for "
                "cancer treatment, with new checkpoint inhibitors showing promising "
                "results in clinical trials. CAR-T cell therapy has demonstrated high "
                "efficacy rates in treating certain blood cancers. Personalized medicine "
                "approaches using genomic sequencing allow doctors to tailor treatments "
                "to individual patients, improving outcomes and reducing side effects. "
                "The combination of AI and drug discovery is accelerating the development "
                "of novel therapeutic agents."
            ),
            published_date="2024-08-10",
            source_domain="example.com",
            extraction_method="trafilatura",
            word_count=78,
        ),
        ArticleData(
            url="https://example.com/space-exploration",
            title="The Future of Space Exploration",
            content=(
                "Space agencies and private companies are racing to establish a permanent "
                "human presence on the Moon and eventually Mars. NASA's Artemis program "
                "aims to return astronauts to the lunar surface, while SpaceX develops "
                "the Starship rocket for deep-space missions. The European Space Agency "
                "and international partners are contributing critical technologies for "
                "sustainable space habitats. Advances in propulsion, life support, and "
                "in-situ resource utilization are making long-duration missions feasible."
            ),
            published_date="2024-04-05",
            source_domain="example.com",
            extraction_method="beautifulsoup",
            word_count=74,
        ),
    ]


@pytest.fixture
def sample_query() -> str:
    return "AI regulations in Europe"
