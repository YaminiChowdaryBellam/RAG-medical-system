"""
Step 4: Hybrid Retrieval — Semantic Search + BM25 + BGE Reranker.

Flow:
  User query
      ↓
  [Parallel]
  Semantic search (Qdrant)  +  BM25 keyword search
      ↓
  Reciprocal Rank Fusion → merge top-20 candidates
      ↓
  BGE Reranker → re-score and keep top-5
      ↓
  Return final chunks with scores
"""

import json
import os
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

CHUNKS_FILE     = Path(__file__).resolve().parent.parent / "data" / "chunks.jsonl"
QDRANT_PATH     = Path(__file__).resolve().parent.parent / "data" / "qdrant_storage"
BM25_CACHE_FILE = Path(__file__).resolve().parent.parent / "data" / "bm25_index.pkl"
COLLECTION_NAME = "medical_docs"

# Bump this whenever tokenize() changes. It's part of the BM25 cache
# fingerprint because a cached index built by a different tokenizer is
# silently wrong rather than obviously broken — query tokens simply stop
# matching indexed tokens and recall quietly degrades, with no error.
TOKENIZER_VERSION = 2

# Three ways to reach Qdrant, tried in this order:
#   1. QDRANT_URL set   → managed Qdrant Cloud (HTTPS + API key)
#   2. QDRANT_HOST set  → self-hosted container on a Docker network (docker-compose)
#   3. neither set      → local file-based mode (local dev, no server needed)
QDRANT_URL     = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_HOST    = os.getenv("QDRANT_HOST")
QDRANT_PORT    = int(os.getenv("QDRANT_PORT", "6333"))
EMBED_MODEL     = "NeuML/pubmedbert-base-embeddings"
RERANKER_MODEL  = "BAAI/bge-reranker-base"   # beat ms-marco-MiniLM-L-6-v2 on every eval metric — see PROGRESS.md Step 11

SEMANTIC_TOP_K  = 20   # candidates from semantic search
BM25_TOP_K      = 20   # candidates from BM25
FINAL_TOP_K     = 5    # kept after reranking


def load_chunks() -> list[dict]:
    chunks = []
    with CHUNKS_FILE.open() as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """
    Lowercase and split on anything non-alphanumeric.

    This must be the ONLY tokenizer BM25 uses — the same function has to run
    over indexed chunk text and over the incoming query, or the two sides
    stop matching. The previous implementation was `text.lower().split()`,
    which left punctuation welded to words: 17% of corpus tokens came out as
    'hand,', 'foot,', 'disease:' and could never match a clean query token
    ('hand', 'foot', 'disease'). Measured effect — the query "treatment for
    hand foot and mouth disease" matched its own chapter's
    Treatment / Management section on only `treatment` and `mouth` (plus the
    stopwords `for`/`and`), so the correct chunk lost the ranking to
    unrelated chapters (Cleft Hand, Polydactyly) that happened to use those
    words cleanly mid-sentence, and the pipeline refused a question the
    corpus could answer.

    Stopwords are deliberately NOT removed: BM25's IDF term already
    down-weights corpus-wide words like "the"/"and", and rank_bm25 floors
    negative IDF, so a hand-maintained stoplist adds a tuning knob and a
    medical-vocabulary risk ("a" in "vitamin a") for no measured gain. If
    that changes, it belongs here behind a TOKENIZER_VERSION bump.
    """
    return _TOKEN_RE.findall(text.lower())


def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    """Tokenize all chunk texts and build a BM25 index."""
    return BM25Okapi([tokenize(c["text"]) for c in chunks])


def _corpus_fingerprint() -> dict:
    """
    Identity of the inputs a cached BM25 index depends on. Size + mtime
    rather than a content hash: hashing 523MB on every startup would cost
    more than it saves, and within one image build (or one local corpus)
    size+mtime changing means the corpus changed. TOKENIZER_VERSION is in
    here because the tokenizer is just as much an input as the file.
    """
    st = CHUNKS_FILE.stat()
    return {
        "size":              st.st_size,
        "mtime_ns":          st.st_mtime_ns,
        "n_chunks":          None,   # filled in by the caller, which has them loaded
        "tokenizer_version": TOKENIZER_VERSION,
    }


def load_or_build_bm25(
    chunks: list[dict],
    cache_file: Path = BM25_CACHE_FILE,
    write_cache: bool = True,
) -> tuple[BM25Okapi, str]:
    """
    Return (index, source) where source is "cache" or "built".

    Building the index is the single most expensive step in API startup —
    ~4s locally but ~40s on Cloud Run's slower vCPUs, on every scale-to-zero
    cold start. Unpickling a prebuilt index replaces that CPU work with a
    disk read. The cache is only trusted when its fingerprint matches the
    current corpus AND tokenizer; on any mismatch, unreadable file, or
    unpickling error it silently falls back to building, so a stale or
    corrupt cache degrades startup time rather than correctness.

    For this to help a Cloud Run cold start the cache must be baked into the
    image at build time (see the Dockerfile) — a container written at
    runtime is discarded when the instance scales to zero.
    """
    fingerprint = _corpus_fingerprint()
    fingerprint["n_chunks"] = len(chunks)

    if cache_file.exists():
        try:
            with cache_file.open("rb") as f:
                cached = pickle.load(f)
            if cached.get("fingerprint") == fingerprint:
                return cached["bm25"], "cache"
            print("  BM25 cache ignored — corpus or tokenizer changed since it was built")
        except Exception as e:
            print(f"  BM25 cache unreadable ({type(e).__name__}: {e}) — rebuilding")

    bm25 = build_bm25_index(chunks)

    if write_cache:
        try:
            tmp = cache_file.with_suffix(".pkl.tmp")
            with tmp.open("wb") as f:
                pickle.dump({"fingerprint": fingerprint, "bm25": bm25}, f, protocol=5)
            tmp.replace(cache_file)   # atomic — never leave a half-written cache behind
        except Exception as e:
            print(f"  could not write BM25 cache ({type(e).__name__}: {e}) — continuing")

    return bm25, "built"


def reciprocal_rank_fusion(
    semantic_hits: list[tuple[str, float]],   # (chunk_id, score)
    bm25_hits:     list[tuple[str, float]],
    k: int = 60
) -> list[str]:
    """
    Merge two ranked lists into one using RRF.
    RRF score = sum of 1 / (k + rank) across both lists.
    Higher score = better combined rank.
    """
    scores: dict[str, float] = {}

    for rank, (chunk_id, _) in enumerate(semantic_hits, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)

    for rank, (chunk_id, _) in enumerate(bm25_hits, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)

    return sorted(scores, key=lambda cid: scores[cid], reverse=True)


class MedicalRetriever:
    def __init__(self, embed_model: str = EMBED_MODEL, query_embed_model: str | None = None,
                 reranker_model: str = RERANKER_MODEL, collection_name: str = COLLECTION_NAME):
        """
        embed_model / query_embed_model split exists for asymmetric dual-encoder
        models (e.g. NCBI MedCPT ships separate Query-Encoder and Article-Encoder
        checkpoints) — for symmetric models (PubMedBERT, BGE) leave
        query_embed_model unset and the same model embeds both sides, as before.
        """
        self.collection_name = collection_name

        print("Loading embedding model...")
        self.embed_model = SentenceTransformer(embed_model)
        self.query_embed_model = (
            SentenceTransformer(query_embed_model) if query_embed_model else self.embed_model
        )

        print("Loading reranker...")
        self.reranker = CrossEncoder(reranker_model)

        print("Connecting to Qdrant...")
        if QDRANT_URL:
            # Qdrant Cloud — HTTPS + API key, no local storage involved
            self.qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        elif QDRANT_HOST:
            # Docker mode — connect to Qdrant container over network
            self.qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        else:
            # Local dev mode — use file-based Qdrant
            self.qdrant = QdrantClient(path=str(QDRANT_PATH))

        print("Loading BM25 index...")
        self.chunks = load_chunks()
        self.chunk_map = {c["chunk_id"]: c for c in self.chunks}
        self.bm25, bm25_source = load_or_build_bm25(self.chunks)
        print(f"  BM25 index from {bm25_source}")
        self.chunk_ids = [c["chunk_id"] for c in self.chunks]
        self.last_timings: dict[str, float] = {}
        # Reused across calls — semantic_search (Qdrant network call) and
        # bm25_search (local CPU scan) are independent but were previously
        # run sequentially; see PROGRESS.md Step 13 for the measured cost of
        # that and the fix.
        self._executor = ThreadPoolExecutor(max_workers=2)

        print(f"Retriever ready — {len(self.chunks)} chunks indexed (collection: {self.collection_name}).\n")

    def embed_query(self, query: str) -> list[float]:
        return self.query_embed_model.encode(query, normalize_embeddings=True).tolist()

    def semantic_search(self, query: str) -> list[tuple[str, float]]:
        """Embed query and search Qdrant for top-K closest chunks."""
        query_vector = self.embed_query(query)

        hits = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=SEMANTIC_TOP_K,
            with_payload=True,
        ).points
        return [(h.payload["chunk_id"], h.score) for h in hits]

    def bm25_search(self, query: str) -> list[tuple[str, float]]:
        """Keyword search using BM25 — good for exact medical terms."""
        tokens = tokenize(query)   # same tokenizer the index was built with
        scores = self.bm25.get_scores(tokens)

        # Get top-K indices sorted by score
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:BM25_TOP_K]
        return [(self.chunk_ids[i], float(scores[i])) for i in top_indices]

    def retrieve(self, query: str) -> list[dict]:
        """
        Full retrieval pipeline:
          1. Semantic search (Qdrant)
          2. BM25 keyword search
          3. Merge with Reciprocal Rank Fusion
          4. Rerank top candidates with BGE
          5. Return top-5 chunks

        Stage-level timings are recorded on self.last_timings (ms) after every
        call — added to get real numbers for where query latency actually
        goes, rather than guessing. See PROGRESS.md Step 13.
        """
        print(f"Query: '{query}'")
        timings: dict[str, float] = {}
        t_start = time.perf_counter()

        # ── 1 & 2: Run both searches concurrently ─────────────────────────────
        # Independent work — one is a Qdrant network round-trip, the other a
        # local CPU-only BM25 scan — so there's no reason to serialize them.
        # Each self-times its own duration (submitting a plain call and timing
        # around .result() would misattribute time once they're running
        # concurrently — whichever finishes first would just show ~0ms).
        def _timed(fn, *a):
            t = time.perf_counter()
            r = fn(*a)
            return r, (time.perf_counter() - t) * 1000

        t_parallel_start = time.perf_counter()
        semantic_future = self._executor.submit(_timed, self.semantic_search, query)
        bm25_future = self._executor.submit(_timed, self.bm25_search, query)

        semantic_hits, timings["semantic_search_ms"] = semantic_future.result()
        bm25_hits, timings["bm25_search_ms"] = bm25_future.result()
        timings["parallel_search_wall_ms"] = (time.perf_counter() - t_parallel_start) * 1000

        print(f"  Semantic: {len(semantic_hits)} candidates")
        print(f"  BM25:     {len(bm25_hits)} candidates")

        # ── 3: Merge with RRF ─────────────────────────────────────────────────
        t0 = time.perf_counter()
        merged_ids = reciprocal_rank_fusion(semantic_hits, bm25_hits)
        candidates = [self.chunk_map[cid] for cid in merged_ids if cid in self.chunk_map]
        timings["rrf_merge_ms"] = (time.perf_counter() - t0) * 1000
        print(f"  After RRF merge: {len(candidates)} unique candidates")

        # ── 4: Rerank with BGE ────────────────────────────────────────────────
        t0 = time.perf_counter()
        pairs = [[query, c["text"]] for c in candidates]
        rerank_scores = self.reranker.predict(pairs)
        if not hasattr(rerank_scores, "__iter__"):
            rerank_scores = [rerank_scores]

        scored = sorted(
            zip(candidates, rerank_scores),
            key=lambda x: x[1],
            reverse=True
        )
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

        # ── 5: Return top-5 ───────────────────────────────────────────────────
        results = []
        for chunk, score in scored[:FINAL_TOP_K]:
            results.append({**chunk, "rerank_score": round(score, 4)})

        timings["total_ms"] = (time.perf_counter() - t_start) * 1000
        timings["n_candidates_reranked"] = len(candidates)
        self.last_timings = timings

        print(f"  After reranking: returning top {len(results)} "
              f"(total {timings['total_ms']:.0f}ms)\n")
        return results


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Retrieval smoke test / BM25 cache builder")
    ap.add_argument("--build-cache", action="store_true",
                    help="Build data/bm25_index.pkl and exit. Touches neither Qdrant nor "
                         "the embedding models, so it runs at Docker build time where no "
                         "credentials exist yet.")
    cli_args = ap.parse_args()

    if cli_args.build_cache:
        t0 = time.perf_counter()
        chunks = load_chunks()
        print(f"Loaded {len(chunks)} chunks in {time.perf_counter() - t0:.1f}s")
        t0 = time.perf_counter()
        _, source = load_or_build_bm25(chunks)
        size_mb = BM25_CACHE_FILE.stat().st_size / 1e6 if BM25_CACHE_FILE.exists() else 0
        print(f"BM25 index from {source} in {time.perf_counter() - t0:.1f}s "
              f"-> {BM25_CACHE_FILE} ({size_mb:.0f} MB)")
        raise SystemExit(0)

    retriever = MedicalRetriever()

    test_queries = [
        "why does acidosis raise calcium levels",
        "treatment for hand foot and mouth disease",
        "mechanism of action of heroin",
    ]

    try:
        for query in test_queries:
            results = retriever.retrieve(query)
            print(f"Top results for: '{query}'")
            for i, r in enumerate(results, 1):
                print(f"  {i}. [{r['rerank_score']:+.3f}] {r['title']}  (PMID {r['pmid']})")
            print()
    finally:
        retriever.qdrant.close()
