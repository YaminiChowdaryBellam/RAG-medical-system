"""
One-off script: generates RAG_Interview_Pitch.docx from the pitch content
synthesized from PROGRESS.md. Not part of the runtime pipeline — a
documentation build script, safe to delete after the .docx is generated.
"""

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT_PATH = "/Users/yamini/Projects/RAG-medical-system/RAG_Interview_Pitch.docx"

ACCENT = RGBColor(0x1F, 0x4E, 0x79)


def set_cell_shading(cell, hex_color):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(shd)


def add_title(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(24)
    run.font.color.rgb = ACCENT


def add_subtitle(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0x59, 0x59, 0x59)


def add_h1(doc, text):
    h = doc.add_heading(text, level=1)
    for run in h.runs:
        run.font.color.rgb = ACCENT


def add_h2(doc, text):
    h = doc.add_heading(text, level=2)
    for run in h.runs:
        run.font.color.rgb = ACCENT


def add_para(doc, text, italic=False, bold=False, size=11):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = italic
    run.bold = bold
    run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(8)
    return p


def add_rich_para(doc, segments, size=11):
    """segments: list of (text, {'bold':bool,'italic':bool,'code':bool})"""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    for text, fmt in segments:
        run = p.add_run(text)
        run.bold = fmt.get("bold", False)
        run.italic = fmt.get("italic", False)
        run.font.size = Pt(size)
        if fmt.get("code"):
            run.font.name = "Consolas"
    return p


def add_bullet(doc, text, bold_lead=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
        p.add_run(text)
    else:
        p.add_run(text)
    p.paragraph_format.space_after = Pt(4)
    return p


def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = ""
        run = hdr_cells[i].paragraphs[0].add_run(h)
        run.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(hdr_cells[i], "1F4E79")
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for para in cells[i].paragraphs:
                for run in para.runs:
                    run.font.size = Pt(10)
    if col_widths:
        for row in table.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def add_divider(doc):
    p = doc.add_paragraph("―" * 40)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in p.runs:
        run.font.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
        run.font.size = Pt(9)


doc = Document()

# Base style
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# ── Title page ────────────────────────────────────────────────────────────
add_title(doc, "Medical RAG System")
add_subtitle(doc, "Interview Pitch — Retrieval-Augmented Generation for Clinical Question Answering")
add_para(doc, "Prepared for: Optum AI Engineer interview  |  Source: PROGRESS.md (project build log)", italic=True, size=10)
add_divider(doc)

# ── 30-second version ───────────────────────────────────────────────────
add_h1(doc, "30-Second Version (the opener)")
add_para(doc,
    "“I built a retrieval-augmented generation system that answers clinical questions "
    "grounded in 9,638 full-text StatPearls medical chapters — not abstracts, the actual "
    "chapter bodies. It's not just a RAG demo; it's an evaluation-driven engineering exercise. "
    "I built a 50-question golden eval set with RAGAS first, then used it to prove every "
    "architectural decision with before/after numbers instead of intuition — including one "
    "change that took retrieval accuracy from 37% to 100% and cut false refusals from 76% to "
    "under 3%. It's got production guardrails — PII screening, prompt-injection defense, a "
    "calibrated groundedness gate, citation validation — and it's deployed live on Google "
    "Cloud Run with a Qdrant Cloud vector store, with measured latency numbers, not guesses.”")

add_divider(doc)

# ── Full story ───────────────────────────────────────────────────────────
add_h1(doc, "The Full Story")

add_h2(doc, "1. The Problem and the Approach")
add_para(doc,
    "Healthcare professionals need fast, trustworthy answers grounded in real clinical "
    "literature — not an LLM's memory, which hallucinates and goes stale. I built a RAG "
    "system over StatPearls, NCBI's free clinical reference textbook: 9,638 chapters covering "
    "diseases, drugs, and procedures, each with a PubMed ID for citation.")
add_para(doc,
    "The core design principle throughout: the system should refuse rather than guess. If the "
    "retrieved content doesn't support an answer, it says so explicitly — “I cannot answer "
    "this based on the available documents” — rather than filling the gap with plausible-"
    "sounding medical misinformation. That's non-negotiable in a clinical context, and it shows "
    "up as a hard rule in the generation prompt, a dedicated eval metric, and a pre-LLM guardrail.")

add_h2(doc, "2. Architecture — Five Stages, Each a Deliberate Choice")

add_rich_para(doc, [
    ("Ingestion. ", {"bold": True}),
    ("Full chapter text, scraped section-by-section from NCBI Bookshelf (the metadata API alone "
     "only serves ~250-word abstracts — the actual clinical detail lives in the chapter body, "
     "which required a different extraction path entirely). Every chapter comes back as a clean "
     "{section_title: text} structure — Etiology, Epidemiology, Treatment/Management, etc. — "
     "which becomes the backbone of everything downstream.", {}),
])

add_rich_para(doc, [
    ("Chunking — section-aware parent-child. ", {"bold": True}),
    ("This is the most important architectural decision in the whole system. Corpus analysis "
     "showed StatPearls sections are wildly uneven: 29.5% are under 100 words (too small to "
     "embed alone with any real signal), 11.3% are over 512 words (too big for one embedding "
     "vector), and the rest sit in a comfortable middle. So instead of a naive fixed-window "
     "slide across the raw text — which would cut mid-sentence and mix unrelated sections into "
     "one vector — I built parent-child chunking with the section as the natural unit: small "
     "sections merge forward into their neighbor, oversized sections split into overlapping "
     "windows, and every chunk carries two fields — a small, focused text field that gets "
     "embedded and searched, and a fuller parent_text field (capped at ~900 words, even for an "
     "8,000-word source section) that's what the LLM actually sees at generation time. Index "
     "small, return large. Compared this against plain recursive splitting explicitly, backed by "
     "a clinical-RAG paper's finding that section-boundary-aware chunking beat fixed windows 87% "
     "to 50% on a clinical decision-support benchmark.", {}),
])

add_rich_para(doc, [
    ("Retrieval — hybrid, with reranking. ", {"bold": True}),
    ("Every query runs semantic search (PubMedBERT embeddings, 768-dim, trained on 30M PubMed "
     "abstracts) and BM25 keyword search in parallel, merged with Reciprocal Rank Fusion, then "
     "reranked by a cross-encoder that reads the query and each candidate together for precision "
     "the bi-encoder alone can't match. Semantic search alone misses exact-term matches (drug "
     "names, dosages); BM25 alone misses paraphrase and synonym matches. Hybrid covers both "
     "failure modes.", {}),
])

add_rich_para(doc, [
    ("Generation. ", {"bold": True}),
    ("GPT-4o, temperature 0 for determinism, a strict system prompt that only allows answers "
     "from the retrieved context, requires numbered citations for every claim, and mandates the "
     "explicit refusal string when context is insufficient.", {}),
])

add_rich_para(doc, [
    ("API. ", {"bold": True}),
    ("FastAPI with Pydantic input validation, rate limiting, and models loaded once at startup "
     "rather than per-request — the standard “validate at the boundary” pattern applied "
     "consistently everywhere in this codebase, including the guardrails layer later.", {}),
])

add_h2(doc, "3. The Evaluation-Driven Story — The Crown Jewel")
add_para(doc,
    "Before touching any of the above as a tuning target, I built the measurement system first. "
    "I verified this ordering wasn't just conventional wisdom — I read the primary source "
    "(Hamel Husain, the practitioner most associated with LLM eval methodology, via O'Reilly) "
    "directly rather than trusting a summary, and cross-checked it against a second independent "
    "source, because the whole point of a two-week project's sequencing shouldn't rest on "
    "cargo-culted advice.")
add_para(doc,
    "The eval harness: a 50-question golden set — 30 single-section factual questions, 8 that "
    "require synthesizing two sections (testing whether retrieval and generation actually "
    "combine information, not just cite the first relevant thing), and 12 deliberately "
    "unanswerable questions covering realistic failure modes (fabricated drugs, out-of-domain "
    "requests, hyper-specific stats not in the corpus). Scored two ways: RAGAS's LLM-judged "
    "metrics (faithfulness, answer relevancy, context precision/recall) for nuance, plus two "
    "custom deterministic metrics — retrieval hit rate and false refusal rate — that don't "
    "require an LLM judge and work across all question types including the unanswerable ones "
    "RAGAS can't cleanly score. Golden set questions are grounded by PMID + section title, not "
    "chunk ID, specifically so the same 50 examples remain valid across chunking rewrites — a "
    "design choice that paid off immediately.")

add_rich_para(doc, [
    ("Here's the number I lead with in an interview: ", {"bold": True}),
    ("holding the retriever, generator, and prompt completely constant and changing exactly one "
     "variable — the chunking scheme — retrieval hit rate went from 36.8% to 100%, and false "
     "refusal rate on genuinely answerable questions dropped from 76.3% to 2.6%. Every RAGAS "
     "metric moved in the same direction by tens of points. That's not “we made a change and "
     "something went up” — it's a controlled experiment with a single independent variable, "
     "and every metric agreeing is itself evidence the measurement is real, not noise.", {}),
])

add_table(
    doc,
    ["Metric", "Before (abstract chunks)", "After (parent-child chunks)", "Δ"],
    [
        ["Retrieval hit rate", "36.8%", "100%", "+63.2 pts"],
        ["Refusal accuracy (unanswerable)", "100%", "100%", "unchanged"],
        ["False refusal rate (answerable)", "76.3%", "2.6%", "−73.7 pts"],
        ["RAGAS faithfulness", "0.886", "0.926", "+0.040"],
        ["RAGAS answer relevancy", "0.203", "0.913", "+0.710"],
        ["RAGAS context precision", "0.233", "0.883", "+0.650"],
        ["RAGAS context recall", "0.216", "0.928", "+0.712"],
    ],
)

add_h2(doc, "4. Benchmarking — Including a Negative Result, On Purpose")
add_para(doc,
    "I benchmarked PubMedBERT against MedCPT, NCBI's own biomedical retriever trained "
    "specifically on 255M PubMed query-article pairs — about as on-domain as an embedding "
    "model can be. Result: a statistical tie, retrieval-level metrics identical, RAGAS scores "
    "within judge noise. I kept PubMedBERT.")
add_para(doc,
    "I include this in the pitch deliberately: it would be easy to assume the fancier, more "
    "specific model wins and switch on vibes. Measuring first showed the earlier chunking fix "
    "was the real lever, and embedding choice was already second-order at this corpus scale — "
    "which is itself a more defensible engineering conclusion than switching models without "
    "proof.")
add_para(doc,
    "The reranker benchmark told the opposite story: BGE-reranker-base beat the original "
    "cross-encoder on every single metric, including pushing false refusal rate to exactly 0%. "
    "Small margins individually, but moving together in the same direction — the signal that "
    "distinguishes a real improvement from noise. Adopted it.")

add_h2(doc, "5. Guardrails — Responsible AI for a Regulated Domain")
add_para(doc, "Five checks, all pure functions, wired in at the API boundary before any retrieval or generation happens:")
add_bullet(doc,
    "regex-based detection of SSNs, phone numbers, emails, MRNs in the incoming question, "
    "blocking before anything gets processed or logged.",
    bold_lead="PII screening — ")
add_bullet(doc,
    "a pattern-based pre-filter plus a hardened system prompt with explicit instruction-"
    "hierarchy language, verified not to cost any answer quality by re-running the full eval "
    "after the change.",
    bold_lead="Prompt-injection defense — ")
add_bullet(doc,
    "refuses before spending an LLM call if the retrieved content isn't confidently relevant. "
    "The threshold wasn't guessed — I pulled the actual reranker score distribution across the "
    "golden set first, discovered the reranker outputs sigmoid-normalized [0,1] scores (not the "
    "raw logits I'd assumed from the old model), and found the unanswerable questions were "
    "bimodal — most scored near zero, but one scored 0.9999 because it was topically relevant "
    "(a real drug) even though the specific question wasn't answerable. Set the threshold with a "
    "comfortable margin below the observed answerable floor, catching 10 of 12 unanswerable "
    "questions pre-LLM while safely deferring the ambiguous ones to the LLM's own judgment, "
    "which the eval had already proven reliable.",
    bold_lead="Groundedness gate — ")
add_bullet(doc,
    "catches a hallucinated out-of-range citation number as a hard grounding failure, not a "
    "cosmetic issue.",
    bold_lead="Citation validation — ")
add_bullet(doc,
    "attached as a structured field on every response.",
    bold_lead="Medical disclaimer — ")

add_h2(doc, "6. Production Readiness — Deployment and Honest Performance Numbers")
add_para(doc,
    "Deployed on Google Cloud Run with Qdrant Cloud as the managed vector store — chosen "
    "deliberately over AWS (the originally planned target) after comparing free-tier permanence "
    "and interview relevance, not just defaulting to whatever was available. Getting there "
    "surfaced and fixed real issues: a Dockerfile that baked API secrets directly into the image "
    "(fixed via Secret Manager), a hardcoded port that doesn't respect Cloud Run's runtime "
    "contract, and a missing IAM binding that blocked the deploy entirely until diagnosed from "
    "the actual error message.")
add_para(doc,
    "I also don't just claim the system is fast — I measured it. Stage-level instrumentation "
    "across 20 real queries showed reranking and generation are 87% of end-to-end latency (36% "
    "and 51% respectively); BM25 and semantic search were smaller than my initial assumption. I "
    "fixed the one genuinely zero-risk issue I found — semantic search and BM25 were coded to "
    "look parallel but ran sequentially — and proved the fix achieved real concurrency (not "
    "just async-looking code that still serializes under Python's GIL) by comparing measured "
    "wall-time against the theoretical best case, which matched almost exactly. The honest "
    "framing: that fix delivered a real but modest ~9% improvement, because it was never the "
    "dominant cost — the actual next levers require re-validating answer quality through the "
    "same eval harness before committing, not just applying them because they'd be faster.")
add_para(doc,
    "On the live deployment, I found and quantified a genuine cold-start-versus-cost tradeoff: "
    "scale-to-zero means the first request after idle pays 20-50 seconds reloading two "
    "transformer models and rebuilding an in-memory BM25 index, versus 4.3 seconds warm. "
    "Eliminating it costs real, continuous money that isn't justified for portfolio-level "
    "traffic — so I kept scale-to-zero and can explain exactly why, with numbers, rather than "
    "being surprised by it in a live demo.")

add_h2(doc, "7. What This Demonstrates")
add_para(doc,
    "Full-stack RAG engineering — ingestion through deployment — but the differentiator isn't "
    "the architecture, it's the discipline: every non-trivial decision (chunking scheme, "
    "embedding model, reranker, groundedness threshold, the parallelization fix) is backed by a "
    "measurement, including the ones that didn't pan out. That's the eval-driven development "
    "practice this whole project was built to demonstrate, and it's a direct answer to what a "
    "healthcare AI role actually needs — not “does it work,” but “how do you know, and how "
    "would you know if it stopped working.”")

add_divider(doc)

# ── Quick reference ─────────────────────────────────────────────────────
add_h1(doc, "Quick-Reference Numbers (Memorize These Five)")
add_table(
    doc,
    ["Claim", "Number"],
    [
        ["Corpus", "9,638 chapters → 111,400 chunks"],
        ["Chunking fix (the headline number)", "retrieval hit rate 36.8%→100%, false refusal 76.3%→2.6%"],
        ["Reranker upgrade", "false refusal 2.63%→0%, every metric improved"],
        ["Embedding benchmark (negative result)", "PubMedBERT vs. MedCPT — statistical tie, kept the simpler one"],
        ["Latency breakdown", "reranking 36% + generation 51% = 87% of ~4.75s; parallelization fix = 9% real gain"],
    ],
)

add_h1(doc, "If They Push Deeper — Where the Detail Lives")
add_bullet(doc,
    "the NCBI parser bug (silently-wrong soup.find() behavior, PROGRESS.md Step 2d) or the "
    "Qdrant Cloud migration incident (elapsed-time-vs-CPU-time diagnostic technique, Step 13) — "
    "both are genuinely good debugging stories, told as anecdotes, not headline material.",
    bold_lead="“Walk me through a bug you hit” → ")
add_bullet(doc,
    "the groundedness gate calibration (Step 12).",
    bold_lead="“How do you validate a threshold isn't arbitrary?” → ")
add_bullet(doc,
    "the wall-time-vs-theoretical-max verification (Step 13).",
    bold_lead="“How do you know your parallelization fix actually worked?” → ")
add_bullet(doc,
    "Steps Remaining: MLflow tracking, CI/CD, reducing reranking/generation latency (with the "
    "quality tradeoff caveat), fixing the sync-in-async-handler concurrency bug, and BM25's "
    "scaling ceiling if the corpus grew significantly.",
    bold_lead="“What would you do with more time?” → ")

doc.save(OUT_PATH)
print(f"Saved: {OUT_PATH}")
