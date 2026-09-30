# Medical RAG System

A production-grade Retrieval-Augmented Generation (RAG) system for clinical question answering, grounded in the full text of 9,638 StatPearls medical chapters — not just abstracts. Built as an evaluation-driven engineering exercise: every architectural decision below (chunking strategy, embedding model, reranker, groundedness threshold) is backed by a measured before/after result, not intuition.

**Live demo:** [rag-medical-api-1016961017735.us-central1.run.app/docs](https://rag-medical-api-1016961017735.us-central1.run.app/docs) — interactive Swagger UI. Runs on Cloud Run's free tier with scale-to-zero, so the first request after idle can take 20–50s (reloading models + rebuilding the keyword index); a warm request is ~4s. Rate-limited to 10 requests/minute per IP.

```bash
curl -X POST https://rag-medical-api-1016961017735.us-central1.run.app/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the mechanism of action of metformin?"}'
```

---

## Why this exists

LLMs hallucinate, and their training data goes stale. A plain LLM asked a clinical question will answer confidently from memory, with no way to verify the claim or know when its knowledge has been superseded. This system instead retrieves relevant passages from a real, citable medical reference corpus and generates an answer that GPT-4o is only allowed to construct from that retrieved context — with mandatory inline citations, and an explicit refusal path when the retrieved content doesn't actually support an answer.

## Architecture

```
User question
     │
     ▼
┌────────────────────────────────────────────────────────────┐
│  Guardrails (pre-check): PII screen, prompt-injection filter │
└────────────────────────────────────────────────────────────┘
     │
     ▼
┌───────────────────────┐     ┌───────────────────────┐
│  Semantic search       │     │  BM25 keyword search   │   (run concurrently)
│  (PubMedBERT + Qdrant) │     │  (rank-bm25)            │
└───────────────────────┘     └───────────────────────┘
     │                               │
     └──────────── Reciprocal Rank Fusion ──────────────┘
                          │
                          ▼
              BGE cross-encoder reranker
                    (top ~35-40 → top 5)
                          │
                          ▼
        Guardrail: groundedness gate (refuse pre-LLM
        if top rerank score is below a calibrated threshold)
                          │
                          ▼
              GPT-4o generation (temp=0, strict
              grounding prompt, mandatory citations)
                          │
                          ▼
        Guardrail: citation validation (reject
        out-of-range citations as a hard failure)
                          │
                          ▼
         Deduplicated, per-section source list +
              medical disclaimer + answer
```

**Data pipeline** (offline, not per-request): NCBI Bookshelf full-text scrape → section-aware parent-child chunking → PubMedBERT embedding → Qdrant indexing.

## Why full text, not abstracts

The obvious approach — index each chapter's ~250-word PubMed abstract — turns out to structurally exclude most of the useful clinical detail (dosing specifics, nursing-team responsibilities, differential diagnoses), which lives in the chapter body. This system scrapes full chapter text section-by-section directly from NCBI Bookshelf instead of relying on the metadata API, which only ever serves the abstract.

## Why section-aware parent-child chunking

Corpus analysis showed StatPearls sections are highly uneven — 29.5% under 100 words, 17.8% over the 384-word chunk-size ceiling. A blind fixed-word-count chunker cuts mid-sentence and mixes unrelated sections into one embedding vector. This system chunks by section instead: small sections merge forward into a neighbor, oversized sections split into overlapping windows, and every chunk carries both a small, focused `text` field (what gets embedded and searched) and a fuller `parent_text` field (what the LLM actually reads at generation time, bounded so an oversized section never floods the prompt).

**Measured impact** — same retriever, same generator, same prompt, only the chunking strategy changed:

| Metric | Fixed-window (abstracts) | Section-aware parent-child |
|---|---|---|
| Retrieval hit rate | 36.8% | **100%** |
| False refusal rate (answerable questions wrongly refused) | 76.3% | **2.6%** |
| RAGAS faithfulness | 0.886 | 0.926 |
| RAGAS answer relevancy | 0.203 | 0.913 |
| RAGAS context precision | 0.233 | 0.883 |
| RAGAS context recall | 0.216 | 0.928 |

## Evaluation

A 50-question golden set (30 single-section factual, 8 requiring synthesis across two sections, 12 deliberately unanswerable) is scored two ways: RAGAS (faithfulness, answer relevancy, context precision/recall, LLM-judged) and two custom deterministic metrics — retrieval hit rate and false-refusal rate — that don't need an LLM judge and cover the unanswerable-question cases RAGAS's reference-based metrics can't cleanly score. Golden examples are grounded by source PMID + section title rather than chunk ID, so the same set stays valid across chunking-strategy changes.

Every architecture change in this project was run through this harness before being adopted — including a benchmark against NCBI's own MedCPT retriever that came back a statistical tie (PubMedBERT was kept, since there was no measured benefit to switching), and a reranker swap that won on every metric and was adopted.

```bash
python src/eval/run_eval.py --label my_experiment       # full 50-example run
python src/eval/run_eval.py --label smoke --limit 10     # fast sanity check
python src/eval/benchmark_latency.py --label my_run      # stage-level latency profiling
```

## Guardrails

Five checks at the API boundary, aimed at the "responsible AI in a regulated domain" requirement:

- **PII screen** — regex-based detection of SSNs, phone numbers, emails, MRNs in the incoming question
- **Prompt-injection defense** — pattern pre-filter plus an instruction-hierarchy system prompt
- **Groundedness gate** — refuses before spending an LLM call if retrieval confidence is below a threshold calibrated against the real score distribution (not guessed)
- **Citation validation** — an out-of-range citation number is treated as a hard grounding failure, not served
- **Medical disclaimer** — attached as a structured field on every response

## Tech stack

| Component | Choice | Why |
|---|---|---|
| Data source | StatPearls via NCBI Bookshelf | Free, citable (PMID per chapter), CC BY-NC-ND |
| Embedding | `NeuML/pubmedbert-base-embeddings` | Domain-trained on 30M PubMed abstracts; benchmarked against NCBI's MedCPT (tie) |
| Vector store | Qdrant (Cloud in production, local file-mode for dev) | Local + cloud modes behind the same client code |
| Keyword search | BM25 (`rank-bm25`) | Catches exact drug names/codes semantic search can miss |
| Reranker | `BAAI/bge-reranker-base` | Beat the original cross-encoder on every eval metric |
| Generation | GPT-4o via LangChain, temperature 0 | Deterministic, citation-mandatory prompt |
| Evaluation | RAGAS + custom harness | Faithfulness/relevancy/precision/recall + hit-rate/refusal metrics |
| API | FastAPI + Pydantic + slowapi rate limiting | |
| Deployment | Google Cloud Run + Qdrant Cloud | Scale-to-zero, permanent free tier |

## Project structure

```
src/
├── data_ingestion/
│   ├── fetch_statpearls.py     # NCBI metadata + full-text scrape
│   └── chunk_statpearls.py     # Section-aware parent-child chunking
├── embed_and_index.py          # PubMedBERT embedding + Qdrant indexing
├── retrieval.py                # Hybrid search (semantic + BM25) + reranking
├── generator.py                # GPT-4o generation with grounding prompt
├── guardrails.py               # PII/injection/groundedness/citation checks
├── api.py                      # FastAPI app
└── eval/
    ├── generate_golden_set.py  # Builds the 50-example eval set
    ├── run_eval.py             # RAGAS + custom metrics harness
    └── benchmark_latency.py    # Stage-level latency profiling
```

## Running locally

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in NCBI_API_KEY, OPENAI_API_KEY

# Full pipeline, from scratch:
python src/data_ingestion/fetch_statpearls.py
python src/data_ingestion/chunk_statpearls.py
python src/embed_and_index.py
uvicorn src.api:app --port 8000
```

Or with Docker:
```bash
docker compose up -d
```

## Data & licensing

StatPearls content is CC BY-NC-ND 4.0 — used here for non-commercial demonstration with attribution (PMID + authors preserved per chapter). Scraped at a polite rate (~2 req/s) with a descriptive User-Agent.

## Roadmap

- CI/CD running the eval suite on every change
- MLflow experiment tracking
- Reduce reranking/generation latency (currently 87% of end-to-end time) — requires re-validating quality via the eval harness, not just applying a faster/cheaper config
- Fix a known concurrency gap: retrieval/generation calls are synchronous inside an async FastAPI handler, capping per-instance throughput under concurrent load
