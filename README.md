---
title: Article Retrieval & Ranking System
emoji: 🔍
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

# Article Retrieval & Ranking System

A high-performance, cost-effective, production-grade retrieval pipeline that fetches articles from 1–1000 web URLs in parallel, extracts their core text, and ranks them by semantic relevance to a query.

The system uses a modern **multi-stage retrieval architecture** to deliver fast, highly accurate rankings without using expensive third-party LLM APIs (like OpenAI, Claude, or Gemini). It runs entirely on local models.

---

## 🏗️ Architecture & Retrieval Pipeline

To balance accuracy, speed, and computational cost, the system utilizes a cascading filtering-and-ranking pipeline:

```
                  ┌──────────────────────┐
                  │ 1-1000 Article URLs  │
                  └──────────┬───────────┘
                             │
                             ▼  [Parallel Async Scraper]
                  ┌──────────────────────┐
                  │   Extracted Texts    │
                  └──────────┬───────────┘
                             │
                             ▼  [Stage 1: BM25 Sparse Search]
                  ┌──────────────────────┐
                  │   Top 50 Articles    │
                  └──────────┬───────────┘
                             │
                             ▼  [Stage 2: Bi-Encoder Dense Search]
                  ┌──────────────────────┐
                  │   Top 10 Articles    │
                  └──────────┬───────────┘
                             │
                             ▼  [Stage 3: Cross-Encoder Reranker]
                  ┌──────────────────────┐
                  │ Final Reranked List  │
                  └──────────┬───────────┘
                             │
                             ▼  [Hybrid Weighted Fusion]
                  ┌──────────────────────┐
                  │ Sorted Ranked Output │
                  └──────────────────────┘
```

1. **Async Parallel Scraping**: Fetches up to 1000 URLs concurrently using `httpx` and `asyncio`, with domain-level rate limiting, timeouts, and user-agent rotation.
2. **Text Extraction**: Extracts clean article content using `trafilatura` (first choice), fallback to `newspaper4k`, and finally fallback to `BeautifulSoup4` with custom heuristic selectors.
3. **Stage 1 (Sparse Retrieval - BM25)**: Evaluates query token frequency across all successfully scraped articles. Extremely fast. Filters down the pool to the top $K$ articles (default: `50`).
4. **Stage 2 (Dense Retrieval - Bi-Encoder)**: Encodes query and articles using a local sentence-transformer model (`BAAI/bge-small-en-v1.5`) and ranks via cosine similarity. Filters down the pool to the top $N$ articles (default: `10`).
5. **Stage 3 (Re-ranking - Cross-Encoder)**: Scores the top $N$ articles using a high-precision cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) which processes query and content jointly to capture deep semantic relevance.
6. **Composite Fusion**: Computes a normalized weighted score across all stages:
   $$\text{Final Score} = w_{\text{bm25}} \cdot S_{\text{bm25}} + w_{\text{bi\_encoder}} \cdot S_{\text{bi\_encoder}} + w_{\text{cross\_encoder}} \cdot S_{\text{cross\_encoder}}$$

---

## 🚀 Getting Started

### Prerequisites
* Python 3.10 or higher
* Docker & Docker Compose (optional, for containerization)

### Local Installation & Setup

1. **Clone or navigate to the repository:**
   ```bash
   cd /Users/raunitsingh/.gemini/antigravity/scratch/article-ranker
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Set environment variables:**
   Copy `.env.example` to `.env` and adjust the variables if needed:
   ```bash
   cp .env.example .env
   ```

5. **Run the FastAPI server:**
   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
   *(Note: The server will download the ML models to the cache directory on first run, which may take a few moments. Subsequent startups are near-instant.)*

---

## 🐳 Docker Deployment

The application is fully containerized. A multi-stage `Dockerfile` and `docker-compose.yml` are provided. The model cache directory is mounted as a volume so models are persisted across container rebuilds.

### Run with Docker Compose
```bash
docker-compose up --build
```
This runs the API server on `http://localhost:8000`.

---

## ⚙️ Configuration Options

All settings can be configured using environment variables prefixed with `RANKER_`. Below are the primary variables you can set in your `.env` file:

| Environment Variable | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `RANKER_DEBUG` | `bool` | `false` | Enable verbose logs and debug output |
| `RANKER_LOG_LEVEL` | `str` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `RANKER_MAX_CONCURRENT_REQUESTS` | `int` | `50` | Maximum parallel scraper connections |
| `RANKER_REQUEST_TIMEOUT` | `float` | `15.0` | HTTP request timeout in seconds |
| `RANKER_MAX_RETRIES` | `int` | `2` | Number of scrape retries on network failures |
| `RANKER_BM25_TOP_K` | `int` | `50` | Number of documents BM25 passes to Bi-Encoder |
| `RANKER_BI_ENCODER_TOP_K` | `int` | `10` | Number of documents Bi-Encoder passes to Cross-Encoder |
| `RANKER_BI_ENCODER_MODEL` | `str` | `BAAI/bge-small-en-v1.5` | Model name for Bi-Encoder stage |
| `RANKER_CROSS_ENCODER_MODEL` | `str` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Model name for Cross-Encoder stage |
| `RANKER_BM25_WEIGHT` | `float` | `0.25` | Weight for BM25 score in fusion |
| `RANKER_BI_ENCODER_WEIGHT` | `float` | `0.35` | Weight for Bi-Encoder score in fusion |
| `RANKER_CROSS_ENCODER_WEIGHT` | `float` | `0.40` | Weight for Cross-Encoder score in fusion |
| `RANKER_ENABLE_CHUNKING` | `bool` | `false` | Split long articles into token-bound chunks before ranking |
| `RANKER_DEFAULT_CHUNK_SIZE` | `int` | `400` | Word/token length for article chunks |
| `RANKER_CHUNK_OVERLAP` | `int` | `50` | Overlap between consecutive chunks |
| `RANKER_MODELS_CACHE_DIR` | `str` | `./models_cache` | Location where local models are stored |

---

## 🔌 API Endpoints

### 1. `POST /search`
Rank a list of URLs against a single search query.

**Request Payload:**
```json
{
  "query": "AI regulations in Europe",
  "urls": [
    "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52021PC0206",
    "https://en.wikipedia.org/wiki/Artificial_Intelligence_Act"
  ],
  "top_n": 5,
  "enable_chunking": false
}
```

**Response Payload:**
```json
{
  "query": "AI regulations in Europe",
  "total_urls": 2,
  "successful_extractions": 2,
  "results": [
    {
      "rank": 1,
      "title": "Artificial Intelligence Act - Wikipedia",
      "url": "https://en.wikipedia.org/wiki/Artificial_Intelligence_Act",
      "source": "wikipedia.org",
      "published_date": null,
      "bm25_score": 0.85,
      "bi_encoder_score": 0.79,
      "cross_encoder_score": 0.92,
      "final_score": 0.857,
      "snippet": "...The Artificial Intelligence Act (AI Act) is a European Union regulation on artificial intelligence..."
    }
  ],
  "processing_time": {
    "scraping": 0.824,
    "bm25": 0.002,
    "bi_encoder": 0.052,
    "cross_encoder": 0.081,
    "total": 0.961
  }
}
```

### 2. `POST /batch-search`
Evaluates multiple queries against the same set of URLs. The system scrapes the URLs **once** and runs the ranking pipeline independently for each query. This avoids redundant HTTP network requests.

**Request Payload:**
```json
{
  "queries": [
    "AI Act EU regulations",
    "Machine learning bias rules"
  ],
  "urls": [
    "https://en.wikipedia.org/wiki/Artificial_Intelligence_Act",
    "https://example.com/some-article"
  ],
  "top_n": 5,
  "enable_chunking": false
}
```

**Response Payload:**
```json
{
  "results": [
    {
      "query": "AI Act EU regulations",
      "total_urls": 2,
      "successful_extractions": 2,
      "results": [...]
    },
    {
      "query": "Machine learning bias rules",
      "total_urls": 2,
      "successful_extractions": 2,
      "results": [...]
    }
  ],
  "total_processing_time": 1.15
}
```

### 3. `GET /health`
Liveness and readiness check. Returns the initialization state of local ML models.
```json
{
  "status": "ok",
  "models_loaded": true,
  "version": "1.0.0",
  "bi_encoder_model": "BAAI/bge-small-en-v1.5",
  "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"
}
```

---

## 🧪 Running Tests

The system comes with a comprehensive pytest suite (including mocks for all network calls and ML models, guaranteeing rapid offline testing).

Run the tests with:
```bash
.venv/bin/pytest -v
```

To run with coverage reporting:
```bash
.venv/bin/pytest --cov=app --cov-report=term-missing
```
