# Use slim Python 3.11 — smaller image than python:3.11
FROM python:3.11-slim

# Prevents Python from writing .pyc files and buffers stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV KMP_DUPLICATE_LIB_OK=TRUE

WORKDIR /app

# Install system dependencies needed by torch and sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (cached layer — only rebuilds if requirements change)
COPY requirements.docker.txt .
RUN pip install --no-cache-dir -r requirements.docker.txt

# Copy source code
COPY src/ ./src/
COPY data/chunks.jsonl ./data/chunks.jsonl
# Deliberately NOT copying .env — secrets are injected as runtime environment
# variables by the deployment target (docker-compose env_file:, Cloud Run
# --set-env-vars / Secret Manager, etc.), never baked into the image.

# Pre-download the embedding + reranker model weights at BUILD time, not
# request time. Without this, a scaled-to-zero Cloud Run instance would
# download ~1GB from the HuggingFace Hub on every cold start — slow,
# network-dependent, and exactly the kind of failure mode that only shows up
# after the first idle period in production, not in local testing.
RUN python3 -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('NeuML/pubmedbert-base-embeddings'); \
CrossEncoder('BAAI/bge-reranker-base')"

# Use the weights cached above and never call the HuggingFace Hub at runtime.
# Without this, sentence-transformers still issues a HEAD request per model to
# check for updates even on a warm cache — and when the Hub rate-limits that
# request (HTTP 429), its retry backoff (~277s) outlives the Cloud Run request
# timeout and the container never reaches a ready state. Observed in
# production on 2026-09-30: every cold start failed with 503 until this was
# set. MUST come after the pre-download above, or the build has nothing to
# download from.
ENV HF_HUB_OFFLINE=1
ENV HF_HUB_DISABLE_TELEMETRY=1

# Prebuild the BM25 index at BUILD time, for exactly the same reason as the
# model weights: building it from the 523MB corpus is ~40s of CPU on Cloud
# Run's vCPUs, and scale-to-zero makes that a cost on every cold start rather
# than a one-off. Unpickling the prebuilt index is a disk read instead
# (~1.4s local). This has to be baked into the image — a cache written at
# runtime is discarded when the instance scales to zero.
RUN python3 src/retrieval.py --build-cache

# Expose FastAPI port (default for local/docker-compose; Cloud Run overrides
# via $PORT at runtime, honored below)
EXPOSE 8000
ENV PORT=8000

# Start the API server — $PORT is set by the platform (Cloud Run sets 8080;
# docker-compose/local runs use the 8000 default above)
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
