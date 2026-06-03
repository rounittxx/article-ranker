# ──────────────────────────────────────────────────────────────────────────────
# Stage 1: Builder — install Python dependencies
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install only what pip needs to compile wheels
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ──────────────────────────────────────────────────────────────────────────────
# Stage 2: Runtime — lean production image
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

LABEL maintainer="Article Ranker Team"
LABEL description="Article Retrieval & Ranking System"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY app/ ./app/

# Download NLTK punkt tokenizer (used by newspaper4k)
RUN python -c "import nltk; nltk.download('punkt_tab', quiet=True)" 2>/dev/null || true

# Models are downloaded on first run or mounted as a volume.
# This keeps the Docker image small (~1.5 GB vs ~3 GB with baked-in models).
ENV RANKER_MODELS_CACHE_DIR=/app/models_cache
RUN mkdir -p /app/models_cache

EXPOSE 8000

# Health-check via the /health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8000/health'); exit(0 if r.status_code == 200 else 1)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
