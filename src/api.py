"""
Step 6: FastAPI REST API — wraps the full RAG pipeline as HTTP endpoints.

Endpoints:
  POST /ask     — submit a medical question, get a grounded answer
  GET  /health  — system status check

Run locally:
  uvicorn src.api:app --reload --port 8000

Example request:
  curl -X POST http://localhost:8000/ask \
       -H "Content-Type: application/json" \
       -d '{"question": "why does acidosis raise calcium levels"}'
"""

import os
import re
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must run BEFORE importing retrieval/generator — both read env vars (e.g.
# QDRANT_URL, QDRANT_API_KEY) as module-level constants at import time, so a
# load_dotenv() call after the import is a no-op for their purposes. No .env
# file exists at all in the Cloud Run deployment (secrets are injected as
# real environment variables instead) — load_dotenv() harmlessly no-ops there.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from generator import MedicalGenerator, REFUSAL_TEXT  # noqa: E402
from retrieval import MedicalRetriever  # noqa: E402
import guardrails  # noqa: E402

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ── Rate limiter — 10 requests/min per IP ─────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Medical RAG API",
    description="Ask plain-English medical questions. Answers are grounded in StatPearls clinical chapters.",
    version="1.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── Load models once at startup — not on every request ───────────────────────
retriever = MedicalRetriever()
generator = MedicalGenerator()


# ── Pydantic models ───────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="The medical question to answer",
        examples=["What is the mechanism of action of metformin?"],
    )


class SourceDoc(BaseModel):
    citation_number: int = Field(
        ...,
        description="Matches the [N] inline citation in `answer` — this entry IS [N], "
                    "not merely the (N-1)th item in this list. Use this field rather "
                    "than array position to connect an inline citation back to its source.",
    )
    cited: bool = Field(
        ...,
        description="True if `answer` actually contains an inline [N] citation for this "
                    "source. False means this document was retrieved and passed the "
                    "groundedness gate, but the model didn't end up drawing a claim from "
                    "it — it's included for transparency about what was retrieved, not "
                    "because it backs something stated in the answer.",
    )
    title:       str
    pmid:        str
    nbk_id:      str
    chunk_count: int = 1        # how many of the retrieved chunks came from this document
    sections:    list[str] = []  # which section(s) of the document those chunks came from


class AskResponse(BaseModel):
    question:       str
    answer:         str
    sources:        list[SourceDoc]
    chunks_used:    int
    model:          str
    cached:         bool
    latency_ms:     float
    disclaimer:     str
    guardrail_flags: list[str] = []


def _source_key(chunk: dict) -> tuple:
    """
    Identity used to decide whether two retrieved chunks are "the same
    source" for citation purposes: same document AND same section(s).
    Two chunks from different sections of the same document are
    deliberately NOT the same source — they're distinct, independently
    verifiable passages, so each gets its own citable entry. Two chunks
    that share the exact same section(s) (e.g. two overlapping-window
    children of one oversized section) ARE the same source and collapse
    together — they're the same underlying passage, just split by the
    chunker's word-window mechanics, not by content.
    """
    return (chunk["pmid"], tuple(chunk.get("section_titles", [])))


def deduplicate_sources(chunks: list[dict]) -> list[dict]:
    """
    Collapse retrieved chunks into one entry per unique (document, section)
    combination — see _source_key() — ordered by first appearance. Each
    entry carries:
      - sections: the section(s) this specific entry covers (e.g.
        ["Etiology"], or ["Differential Diagnosis", "Surgical Oncology"]
        if the chunker merged two small sections into one parent group) —
        every entry's citation number now points at one precise, unambiguous
        section, not a document with an internal list of several
      - chunk_count: how many originally-retrieved chunks map to this exact
        (document, section) pair — >1 only when the same section was split
        into multiple overlapping windows that both made the top-5
    Two chunks from the SAME document but DIFFERENT sections produce two
    SEPARATE entries here, each independently citable — that's the whole
    point of keying on section, not just document. The list still fully
    accounts for every retrieved chunk (sum(chunk_count) == len(chunks)),
    just reorganized for display, never dropping data. Full chunk-level
    detail (exact rerank score per chunk) still lives in `chunks` itself —
    only the API's outward-facing response is deduplicated, never the
    context passed to the LLM or the citation-validation guardrail.

    NOTE: this ordering does NOT reliably match the LLM's own [1][2][3]
    citation numbers in the answer text — those refer to original chunk
    *positions* (1..len(chunks)), not this list's order, and the two only
    coincide when no duplicate (document, section) pair appears before
    every unique one has been seen once. See remap_citations(), which is
    what actually keeps citation numbers consistent with this list.
    """
    by_key: dict[tuple, dict] = {}
    order: list[tuple] = []
    for c in chunks:
        key = _source_key(c)
        if key not in by_key:
            by_key[key] = {
                "title":       c["title"],
                "pmid":        c["pmid"],
                "nbk_id":      c["nbk_id"],
                "sections":    list(c.get("section_titles", [])),
                "chunk_count": 0,
            }
            order.append(key)
        by_key[key]["chunk_count"] += 1
    return [by_key[k] for k in order]


def remap_citations(answer: str, chunks: list[dict], deduped_sources: list[dict]) -> str:
    """
    Renumber every [N] citation in `answer` so N always means
    deduped_sources[N-1] — never the original 1-indexed position in
    `chunks` that the LLM actually saw. Without this, a citation like [3]
    can silently point at the wrong entry (or a source that got merged
    away entirely) once deduplicate_sources() has reordered/collapsed the
    list, because the LLM's numbering and the deduplicated list's ordering
    only coincide by chance, not by construction. Must use the SAME
    (document, section) key as deduplicate_sources() — keying on pmid alone
    would be wrong here, since two entries can now share a pmid (different
    sections of the same document) and a pmid-only lookup would silently
    collapse onto whichever entry happened to be stored last. Must run on
    the ORIGINAL answer text — after guardrails.validate_citations() has
    already checked it against `chunks` (the LLM's real numbering), not
    after.
    """
    pos_to_key = {i + 1: _source_key(c) for i, c in enumerate(chunks)}
    key_to_new_index = {
        (s["pmid"], tuple(s["sections"])): i + 1
        for i, s in enumerate(deduped_sources)
    }

    def _replace(match: re.Match) -> str:
        old_num = int(match.group(1))
        key = pos_to_key.get(old_num)
        new_num = key_to_new_index.get(key, old_num) if key else old_num
        return f"[{new_num}]"

    return re.sub(r"\[(\d+)\]", _replace, answer)


def build_source_docs(deduped_sources: list[dict], answer: str) -> list["SourceDoc"]:
    """
    Attach the two fields the raw `sources` list can't carry on its own:
    citation_number (1-indexed position in THIS list — guaranteed by
    remap_citations() to equal the [N] this source is cited as, so a
    consumer never has to infer it from array position) and cited
    (whether `answer`, post-remap, actually contains that [N] — some
    retrieved, groundedness-gate-passing sources never end up backing a
    claim the model chose to make, and this makes that visible instead of
    silently indistinguishable from an actually-cited source).
    """
    cited_numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return [
        SourceDoc(citation_number=i + 1, cited=(i + 1) in cited_numbers, **s)
        for i, s in enumerate(deduped_sources)
    ]


class HealthResponse(BaseModel):
    status:         str
    chunks_indexed: int
    model:          str
    cache_size:     int


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/ask", response_model=AskResponse)
@limiter.limit("10/minute")
async def ask(request: Request, body: AskRequest):
    """
    Submit a medical question and receive a grounded, cited answer.

    - Retrieves the top 5 most relevant StatPearls chunks
    - Passes them to GPT-4o with a strict medical system prompt
    - Returns the answer with source citations and latency
    """
    question = body.question.strip()

    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    # Guardrails 1 & 2 — screen the incoming question before it touches
    # retrieval or generation at all (validate at the boundary, same
    # principle as the Pydantic length checks and rate limiting above).
    pii_found = guardrails.screen_pii(question)
    if pii_found:
        raise HTTPException(
            status_code=400,
            detail=f"Question appears to contain personal identifiers ({', '.join(pii_found)}). "
                   "Please remove identifying information and rephrase your question.",
        )
    if guardrails.detect_prompt_injection(question):
        raise HTTPException(
            status_code=400,
            detail="Question could not be processed. Please rephrase as a direct clinical question.",
        )

    start = time.perf_counter()
    flags: list[str] = []

    chunks = retriever.retrieve(question)

    # Guardrail 3 — groundedness gate: refuse before spending an LLM call if
    # retrieval didn't find anything confidently relevant.
    if not guardrails.passes_groundedness_gate(chunks):
        flags.append("groundedness_gate")
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return AskResponse(
            question=question,
            answer=REFUSAL_TEXT,
            sources=[],
            chunks_used=0,
            model=generator.llm.model_name,
            cached=False,
            latency_ms=latency_ms,
            disclaimer=guardrails.MEDICAL_DISCLAIMER,
            guardrail_flags=flags,
        )

    result = generator.generate(question, chunks)

    # Guardrail 4 — citation validation: an out-of-range [N] citation is a
    # hard grounding violation (a source number that was never retrieved),
    # not something to serve to a clinician even partially.
    is_valid, bad_citations = guardrails.validate_citations(result["answer"], len(chunks))
    if not is_valid:
        flags.append("citation_validation_failed")
        answer, sources, chunks_used = REFUSAL_TEXT, [], 0
    else:
        sources = deduplicate_sources(chunks)
        answer = remap_citations(result["answer"], chunks, sources)
        chunks_used = result["chunk_count"]

    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return AskResponse(
        question=question,
        answer=answer,
        sources=build_source_docs(sources, answer),
        chunks_used=chunks_used,
        model=result["model"],
        cached=result["cached"],
        latency_ms=latency_ms,
        disclaimer=guardrails.MEDICAL_DISCLAIMER,
        guardrail_flags=flags,
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Returns system status — useful for deployment monitoring."""
    return HealthResponse(
        status="ok",
        chunks_indexed=len(retriever.chunks),
        model=generator.llm.model_name,
        cache_size=len(generator._cache),
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )
