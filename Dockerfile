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

# Expose FastAPI port (default for local/docker-compose; Cloud Run overrides
# via $PORT at runtime, honored below)
EXPOSE 8000
ENV PORT=8000

# Start the API server — $PORT is set by the platform (Cloud Run sets 8080;
# docker-compose/local runs use the 8000 default above)
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
