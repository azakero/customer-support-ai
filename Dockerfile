# syntax=docker/dockerfile:1

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    NLTK_DATA=/app/nltk_data \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers

WORKDIR /app

# System deps (minimal).
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install a pinned uv so image builds are reproducible.
COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /uvx /bin/

# Copy dependency manifests first so this layer caches independently of app code.
COPY pyproject.toml uv.lock ./

# Install runtime deps first (better layer caching).
# - `uv export` writes the locked runtime set (the notebooks group is excluded).
# - torch/nvidia/cuda/triton lines are dropped, then `--torch-backend cpu`
#   resolves a CPU-only torch from PyTorch's CPU index instead of pulling
#   multi-GB CUDA wheels that this app never uses.
RUN uv export --frozen --no-dev --no-hashes --no-emit-project \
        --format requirements-txt -o /tmp/requirements.txt \
    && grep -vE '^(torch|nvidia-|cuda-|triton)' /tmp/requirements.txt > /tmp/requirements-runtime.txt \
    && uv pip install --system --torch-backend cpu -r /tmp/requirements-runtime.txt \
    && rm -f /tmp/requirements*.txt

# Copy application code and model artifacts.
COPY app ./app
COPY scripts ./scripts
COPY alembic.ini ./alembic.ini
COPY models ./models
COPY README.md ./

# NLTK data is pre-baked from committed archives so the build never depends on
# a flaky runtime download from GitHub. Only these corpora are used:
#   punkt_tab + stopwords + wordnet (omw-1.4 is not needed for English).
COPY docker/nltk_data /tmp/nltk_data
RUN mkdir -p /app/nltk_data/tokenizers /app/nltk_data/corpora \
    && python -c "import zipfile; zipfile.ZipFile('/tmp/nltk_data/punkt_tab.zip').extractall('/app/nltk_data/tokenizers')" \
    && python -c "import zipfile; zipfile.ZipFile('/tmp/nltk_data/stopwords.zip').extractall('/app/nltk_data/corpora')" \
    && python -c "import zipfile; zipfile.ZipFile('/tmp/nltk_data/wordnet.zip').extractall('/app/nltk_data/corpora')" \
    && rm -rf /tmp/nltk_data \
    && chmod -R a+rX /app/nltk_data

# Pre-download the embedding model so container cold starts do not hit the
# Hugging Face Hub. app/ai/embeddings/model.py loads it at import time.
RUN mkdir -p "$HF_HOME" "$SENTENCE_TRANSFORMERS_HOME" \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && chmod -R a+rwX /app/.cache

# Hugging Face Spaces runs containers as a non-root user and expects port 7860.
EXPOSE 7860

# Run migrations (if DATABASE_URL is configured) then start the API.
# For HF Spaces / stateless deploys, migrations are best-effort on boot.
CMD ["sh", "-c", "alembic upgrade head || echo 'alembic upgrade skipped'; exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
