"""
Step 3: Embed all chunks with PubMedBERT and index into Qdrant (local mode).

Run:
    python src/embed_and_index.py

What this does:
  1. Loads every chunk from data/chunks.jsonl
  2. Converts each chunk's text into a 768-dim vector using PubMedBERT
  3. Stores all vectors + metadata into a local Qdrant collection
     (saved to data/qdrant_storage/ — no Docker needed)
"""

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

CHUNKS_FILE     = Path(__file__).resolve().parent.parent / "data" / "chunks.jsonl"
QDRANT_PATH     = Path(__file__).resolve().parent.parent / "data" / "qdrant_storage"
COLLECTION_NAME = "medical_docs"
MODEL_NAME      = "NeuML/pubmedbert-base-embeddings"   # PubMedBERT fine-tuned for embeddings
BATCH_SIZE      = 32
VECTOR_DIM      = 768

# Same three-way connection logic as retrieval.py — see there for details.
QDRANT_URL     = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_HOST    = os.getenv("QDRANT_HOST")
QDRANT_PORT    = int(os.getenv("QDRANT_PORT", "6333"))


def get_qdrant_client() -> QdrantClient:
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    if QDRANT_HOST:
        return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(QDRANT_PATH))


def load_chunks() -> list[dict]:
    chunks = []
    with CHUNKS_FILE.open() as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def embed_in_batches(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    all_vectors = []
    total = len(texts)
    for i in range(0, total, BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        vectors = model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
        all_vectors.extend(vectors.tolist())
        if (i // BATCH_SIZE + 1) % 10 == 0:
            print(f"  Embedded {min(i + BATCH_SIZE, total)}/{total} chunks")
    return all_vectors


def main():
    ap = argparse.ArgumentParser(description="Embed chunks and index into Qdrant")
    ap.add_argument("--model", default=MODEL_NAME,
                     help="SentenceTransformer model to embed chunk text with (for "
                          "benchmarking alternatives — defaults to the production model)")
    ap.add_argument("--collection", default=COLLECTION_NAME,
                     help="Qdrant collection name (use a distinct name when benchmarking "
                          "so the production collection isn't overwritten)")
    ap.add_argument("--resume", action="store_true",
                     help="Resume an interrupted upload instead of dropping the collection "
                          "(only safe if chunks.jsonl hasn't changed since the interrupted run)")
    args = ap.parse_args()

    # ── 1. Load chunks ────────────────────────────────────────────────────────
    print("Loading chunks...")
    chunks = load_chunks()
    print(f"  {len(chunks)} chunks loaded from {CHUNKS_FILE.name}")

    # ── 2. Load embedding model ───────────────────────────────────────────────
    print(f"\nLoading embedding model: {args.model}")
    print("  (downloads on first run, cached after that)")
    model = SentenceTransformer(args.model)
    vector_dim = model.get_sentence_embedding_dimension()
    print(f"  Model ready. Output dimension: {vector_dim}")

    # ── 3. Embed all chunks ───────────────────────────────────────────────────
    print(f"\nEmbedding {len(chunks)} chunks (batch size {BATCH_SIZE})...")
    texts = [c["text"] for c in chunks]
    vectors = embed_in_batches(model, texts)
    print(f"  Done. Each vector: {len(vectors[0])} dimensions")

    # ── 4. Connect to Qdrant (cloud, docker, or local file — see get_qdrant_client) ──
    target = QDRANT_URL or (f"{QDRANT_HOST}:{QDRANT_PORT}" if QDRANT_HOST else QDRANT_PATH)
    print(f"\nConnecting to Qdrant at {target}...")
    client = get_qdrant_client()

    # Drop and recreate collection UNLESS --resume was passed and it already
    # has points — a remote (cloud) upload can die partway through on a
    # transient network error, and re-embedding 111K chunks from scratch to
    # retry is expensive. Point IDs are assigned 0..N-1 in chunks.jsonl file
    # order (see below), so "skip the first K points already uploaded" is
    # safe to resume from AS LONG AS chunks.jsonl hasn't changed since the
    # interrupted run — true within one indexing session, not guaranteed
    # across one (don't --resume after regenerating chunks.jsonl).
    existing = [c.name for c in client.get_collections().collections]
    resume_from = 0
    if args.collection in existing:
        if args.resume:
            resume_from = client.get_collection(args.collection).points_count
            print(f"  Resuming '{args.collection}' — {resume_from} points already uploaded")
        else:
            client.delete_collection(args.collection)
            print(f"  Dropped existing '{args.collection}' collection")

    if resume_from == 0:
        client.create_collection(
            collection_name=args.collection,
            vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
        )
        print(f"  Created collection '{args.collection}'")

    # ── 5. Upload vectors + metadata ──────────────────────────────────────────
    print(f"\nUploading {len(chunks)} points to Qdrant...")
    points = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        points.append(PointStruct(
            id=i,
            vector=vector,
            payload={
                "chunk_id":       chunk["chunk_id"],
                "pmid":           chunk["pmid"],
                "nbk_id":         chunk["nbk_id"],
                "title":          chunk["title"],
                "text":           chunk["text"],
                "parent_text":    chunk["parent_text"],
                "chunk_index":    chunk["chunk_index"],
                "total_chunks":   chunk["total_chunks"],
                "section_titles": chunk["section_titles"],
                "authors":        chunk["authors"],
                "pub_date":       chunk["pub_date"],
            }
        ))

    # Remote (cloud) uploads are prone to transient network resets — smaller
    # batches over the network + retries with backoff, vs. one big local
    # file write which doesn't need either.
    is_remote = bool(QDRANT_URL or QDRANT_HOST)
    upload_batch = 64 if is_remote else 256
    max_retries = 5

    to_upload = points[resume_from:]
    if resume_from:
        print(f"  Skipping first {resume_from} already-uploaded points, {len(to_upload)} remaining")

    for i in range(0, len(to_upload), upload_batch):
        batch = to_upload[i: i + upload_batch]
        for attempt in range(1, max_retries + 1):
            try:
                client.upsert(collection_name=args.collection, points=batch)
                break
            except Exception as e:
                if attempt == max_retries:
                    raise
                wait = 2 ** attempt
                print(f"  Upload error on batch at offset {resume_from + i} "
                      f"(attempt {attempt}/{max_retries}): {e} — retrying in {wait}s")
                time.sleep(wait)
        if (i // upload_batch + 1) % 20 == 0:
            print(f"  Uploaded {resume_from + i + len(batch)}/{len(points)} points")

    info = client.get_collection(args.collection)
    print(f"  Uploaded. Total points in Qdrant: {info.points_count}")

    print(f"\n✓ Indexing complete.")
    print(f"  Collection : {args.collection}")
    print(f"  Vectors    : {info.points_count}")
    print(f"  Dimensions : {vector_dim}")
    print(f"  Storage    : {QDRANT_PATH}")


if __name__ == "__main__":
    main()
