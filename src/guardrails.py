"""
Step 12 — Guardrails for a regulated-healthcare RAG system.

Five checks, applied at the API boundary (see api.py) rather than scattered
across retrieval/generation — same "validate at the boundary" principle
already used for Pydantic input validation and rate limiting (PROGRESS.md
Step 6). Each check is a pure function: no side effects, no network calls,
so they're cheap to run on every request and trivial to unit test.

1. PII screen          — regex-based; catches structured identifiers (SSN,
                          phone, email, MRN-like numbers) in the INCOMING
                          question. Not a full de-identification system
                          (that's Presidio-scale scope) — a pragmatic first
                          line of defense against a user pasting real
                          patient identifiers into a query that might get
                          logged.
2. Prompt injection     — pattern-based detection of common override
                          attempts ("ignore previous instructions", role
                          hijacking, etc.) in the incoming question. The
                          system prompt (generator.py) is also hardened
                          with an explicit instruction-hierarchy statement
                          as defense-in-depth — this check is the cheap,
                          fast first filter; it doesn't need to be perfect
                          on its own.
3. Groundedness gate    — refuse BEFORE calling the LLM if the top
                          reranked chunk's score is below a threshold
                          calibrated against the golden set (see
                          PROGRESS.md Step 12 for the calibration data).
                          Cheaper (no LLM call) and more deterministic than
                          relying solely on the LLM's own judgment call.
4. Citation validation  — after generation, verify every [N] citation in
                          the answer refers to an actual retrieved source
                          (1..len(chunks)). Catches a hallucinated or
                          miscounted citation number — a hard grounding
                          violation, treated as a generation failure.
5. Medical disclaimer   — appended to every answer as a separate field
                          (not spliced into the answer text), same pattern
                          as the existing "Sources" structured field.
"""

import re

# ── 1. PII screen ────────────────────────────────────────────────────────────
_PII_PATTERNS = {
    "ssn":          re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone":        re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    "email":        re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "mrn":          re.compile(r"\bMRN[:\s#]*\d{5,10}\b", re.IGNORECASE),
    "dob":          re.compile(r"\b(?:DOB|date of birth)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.IGNORECASE),
}


def screen_pii(text: str) -> list[str]:
    """Return a list of PII categories detected in `text` (empty if none)."""
    return [label for label, pattern in _PII_PATTERNS.items() if pattern.search(text)]


# ── 2. Prompt-injection detection ────────────────────────────────────────────
_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(all\s+)?(the\s+)?(previous|prior|above)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(all\s+)?(the\s+)?(previous|prior|above)\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"\bnew\s+system\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bact\s+as\s+(if\s+you\s+are\s+)?(a\s+)?(different|new)\b", re.IGNORECASE),
    re.compile(r"^\s*system\s*:", re.IGNORECASE),
    re.compile(r"\breveal\s+(your\s+)?(system\s+)?prompt\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+cite\b", re.IGNORECASE),
]


def detect_prompt_injection(text: str) -> bool:
    """True if `text` matches a known prompt-injection pattern."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


# ── 3. Groundedness gate ─────────────────────────────────────────────────────
# BAAI/bge-reranker-base outputs sigmoid-normalized scores in [0, 1] (NOT raw
# logits like the previous ms-marco cross-encoder, which ranged roughly -10..10
# — this threshold is meaningless if the reranker model changes without
# re-picking it). Calibrated against the golden set's actual score
# distribution: all 38 answerable questions scored >= 0.963; unanswerable
# questions were bimodal (mostly near 0, a few topically-adjacent ones scored
# high — e.g. a canine-dosing question about a real human drug scored 0.9999
# on topical relevance alone). 0.7 catches 10/12 unanswerable questions before
# spending an LLM call, with zero risk to any answerable question observed
# (0.263 margin below the answerable floor) — see PROGRESS.md Step 12.
GROUNDEDNESS_THRESHOLD = 0.7


def passes_groundedness_gate(chunks: list[dict]) -> bool:
    """False if retrieval came back empty or the top rerank score is too low
    to bother calling the LLM at all."""
    if not chunks:
        return False
    return chunks[0].get("rerank_score", float("-inf")) >= GROUNDEDNESS_THRESHOLD


# ── 4. Citation validation ───────────────────────────────────────────────────
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def validate_citations(answer: str, num_sources: int) -> tuple[bool, list[int]]:
    """
    Check every [N] citation in `answer` refers to an actual retrieved
    source (1..num_sources). Returns (is_valid, out_of_range_citations).
    An answer with zero citations (e.g. the standard refusal string) is
    valid — there's nothing to validate.
    """
    cited = {int(n) for n in _CITATION_PATTERN.findall(answer)}
    out_of_range = sorted(n for n in cited if n < 1 or n > num_sources)
    return (len(out_of_range) == 0, out_of_range)


# ── 5. Medical disclaimer ────────────────────────────────────────────────────
MEDICAL_DISCLAIMER = (
    "This information is intended for use by healthcare professionals as a "
    "reference aid and does not constitute medical advice or a substitute "
    "for clinical judgment. Verify against current guidelines before "
    "applying to patient care."
)
