"""
Generates RAG_Healthcare_Interview_QA.docx — 30 Q&A on RAG-in-healthcare,
every answer grounded in this project's actual PROGRESS.md facts/numbers,
organized by the categories real RAG interviews (and UHG's own postings)
actually cover. Companion to RAG_Interview_Pitch.docx.
"""

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT_PATH = "/Users/yamini/Projects/RAG-medical-system/RAG_Healthcare_Interview_QA.docx"
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
QCOLOR = RGBColor(0xB0, 0x3A, 0x2E)


def set_cell_shading(cell, hex_color):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(shd)


def add_title(doc, text):
    p = doc.add_paragraph()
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


def add_para(doc, text, italic=False, size=10):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = italic
    run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(6)
    return p


def add_q(doc, num, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(f"Q{num}. {text}")
    run.bold = True
    run.font.size = Pt(12)
    run.font.color.rgb = QCOLOR
    return p


def add_a(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(11)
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
                    run.font.size = Pt(9)
    if col_widths:
        for row in table.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_divider(doc):
    p = doc.add_paragraph("―" * 40)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in p.runs:
        run.font.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
        run.font.size = Pt(9)


doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# ── Title ─────────────────────────────────────────────────────────────
add_title(doc, "RAG in Healthcare — Interview Q&A")
add_subtitle(doc, "30 questions real interviews ask, answered from this project's actual numbers and decisions")
add_para(doc, "Companion to RAG_Interview_Pitch.docx  |  Source: PROGRESS.md + research on RAG/healthcare interview patterns", italic=True)
add_divider(doc)

add_para(doc,
    "Research note: UnitedHealth Group's own AI/ML Engineer postings (LLM, RAG, Agentic AI) "
    "explicitly list “design a RAG system to answer clinical queries while minimizing "
    "hallucinations” as an expected interview topic. The categories below reflect that plus "
    "general RAG interview patterns from DataCamp, Credo Systemz, and healthcare-RAG guidance "
    "from Genzeon and a 2026 MDPI paper on citation-enforced prompting for medical hallucination "
    "reduction.")

CATEGORIES = []

# ═══════════════════════════════════════════════════════════════════════
add_h1(doc, "1. RAG Fundamentals & Why Healthcare Needs It")

add_q(doc, 1, "What is RAG, and why use it instead of a fine-tuned or plain LLM for a healthcare QA system?")
add_a(doc,
    "RAG separates knowledge from reasoning: the LLM's job is language and synthesis, not being "
    "a database. A plain LLM answers from parametric memory, which hallucinates and goes stale "
    "the moment guidelines change. Fine-tuning bakes knowledge into weights, which is expensive "
    "to update and still doesn't give you a citation trail. In my system, every answer is "
    "generated only from retrieved StatPearls passages, and the system can point to exactly "
    "which chapter and PMID supports each claim — which fine-tuning alone can't give you, and a "
    "plain LLM definitely can't.")

add_q(doc, 2, "Why is hallucination especially dangerous in healthcare, and how does RAG mitigate it — not eliminate it?")
add_a(doc,
    "A hallucinated dosage or contraindication isn't a UX annoyance, it's a patient-safety "
    "incident. RAG reduces hallucination risk by grounding generation in retrieved text, but it "
    "doesn't eliminate it — the LLM can still misread or over-generalize from correct context. "
    "That's why I didn't stop at “add retrieval”: the system prompt hard-requires numbered "
    "citations for every claim, a groundedness gate refuses before generation if retrieval "
    "confidence is low, and citation validation after generation catches an out-of-range "
    "citation as a hard failure rather than serving a partially-trusted answer. RAG is necessary "
    "but not sufficient — the guardrails around it are what actually bound the risk.")

add_q(doc, 3, "RAG vs. fine-tuning — when would you choose one over the other?")
add_a(doc,
    "Fine-tuning is for teaching a model a task, style, or behavior pattern; RAG is for giving it "
    "access to facts that change or are too specific/large to memorize. Clinical knowledge is "
    "exactly the second case — StatPearls has 9,638 chapters and gets updated; fine-tuning a "
    "model on that corpus would need re-training on every update and still couldn't cite sources. "
    "The two aren't mutually exclusive in production — you could fine-tune for the *citation "
    "format and refusal behavior* while using RAG for the *facts* — but for this project RAG "
    "alone with a strict system prompt was sufficient and much cheaper to iterate on.")

# ═══════════════════════════════════════════════════════════════════════
add_h1(doc, "2. Data & Chunking")

add_q(doc, 4, "Why StatPearls over other data sources — PDFs, raw PubMed abstracts, EHR data?")
add_a(doc,
    "Three reasons: it's free, structurally clean (already section-labeled — Etiology, "
    "Treatment/Management, etc. — no PDF table-extraction mess), and every chapter carries a "
    "PMID for citation. PubMed abstracts alone were my first (wrong) approach — see Q7. EHR data "
    "is a different problem entirely: that's patient-specific structured/unstructured clinical "
    "notes requiring PHI handling and a completely different retrieval pattern (usually "
    "structured queries plus RAG over guidelines, not RAG over the notes themselves).")

add_q(doc, 5, "Walk me through your chunking strategy and why you chose it over simpler alternatives.")
add_a(doc,
    "Section-aware parent-child chunking. Corpus analysis showed 29.5% of StatPearls sections "
    "are under 100 words (too small to embed alone) and 11.3% are over 512 words (too big for "
    "one vector), with the rest in between. So: small sections merge forward into their "
    "neighbor, oversized sections split into overlapping 384-word windows, and every chunk keeps "
    "two fields — a focused `text` field that gets embedded, and a fuller `parent_text` field "
    "(capped at ~900 words even for an 8,000-word source section) that the LLM actually sees at "
    "generation time. I considered plain recursive character splitting first — the default in "
    "most RAG tutorials — but it ignores document structure entirely and would cut mid-sentence "
    "across topic boundaries. A clinical-RAG paper backed this up empirically: section-aware "
    "chunking hit 87% vs. 50% for fixed-window baselines on a clinical decision-support task.")

add_q(doc, 6, "How do you decide chunk size in general, and what's the tradeoff?")
add_a(doc,
    "It's a precision/context tradeoff, and the honest answer is it depends on the embedding "
    "model's effective range and the shape of your source documents, not a universal constant. "
    "Too small and you lose context (a fragment with no surrounding meaning embeds poorly and "
    "confuses the reader model); too large and the embedding vector averages over multiple "
    "unrelated ideas, diluting precision, and you risk hitting the model's token limit "
    "(PubMedBERT truncates silently past 512 tokens ≈ 384 words, which is where my chunk "
    "target came from). My answer to “what's the right chunk size” specifically was: don't "
    "pick one — let document structure (the section boundaries StatPearls already gives you) "
    "decide it, and only fall back to fixed windows where a section is too big to be one chunk.")

add_q(doc, 7, "What data quality issues did you encounter, and how did you catch them?")
add_a(doc,
    "The most consequential one: my first ingestion pass was only fetching the ~250-word PubMed "
    "abstract per chapter, not the actual chapter body — NCBI's metadata API doesn't serve full "
    "text at all, only the citation-level abstract. I caught it by checking my own pipeline's "
    "output word counts against what StatPearls chapters structurally contain (each lists ~14 "
    "real sections), not by trusting that the ingestion script “ran successfully.” A pipeline "
    "that runs without errors and a pipeline that produces the right data are different claims, "
    "and only checking the second one actually validates anything. Fixed by scraping the full "
    "chapter HTML directly instead of relying on the metadata API for content it was never "
    "designed to serve.")

# ═══════════════════════════════════════════════════════════════════════
add_h1(doc, "3. Embeddings & Retrieval")

add_q(doc, 8, "Why domain-specific embeddings (PubMedBERT) instead of general-purpose (e.g. OpenAI embeddings)?")
add_a(doc,
    "PubMedBERT is trained on 30M PubMed abstracts, so it already understands that "
    "“myocardial infarction” and “MI” are the same concept and that clinical terminology "
    "has different statistical structure than general web text. But I didn't just assume "
    "domain-specific wins — I benchmarked it against MedCPT, NCBI's own retriever trained on "
    "255M PubMed query-article pairs, expecting MedCPT to win since it's even more on-domain. "
    "Result was a statistical tie. I kept PubMedBERT because there was no measured benefit to "
    "switching and MedCPT's dual-encoder architecture (separate query/document models) adds real "
    "operational complexity for zero proven gain on this corpus.")

add_q(doc, 9, "Why hybrid search — semantic plus BM25 — instead of just vector search?")
add_a(doc,
    "Semantic search is great at meaning and paraphrase but can miss exact terms — a drug name, "
    "dosage, or ICD code that needs to match literally, not conceptually. BM25 catches exactly "
    "that. My pipeline runs both, merges results with Reciprocal Rank Fusion, then reranks. "
    "Neither alone is sufficient for clinical text specifically, because clinical queries mix "
    "precise terminology (needs keyword matching) with conceptual questions (needs semantic "
    "understanding).")

add_q(doc, 10, "What's the role of the reranker, and why not just retrieve the top-5 directly from vector search?")
add_a(doc,
    "A bi-encoder (the embedding model) encodes the query and each document independently, then "
    "compares vectors — fast enough to search thousands of chunks, but it never lets the query "
    "and document actually attend to each other. A cross-encoder reranker reads the query and "
    "one candidate together in a single forward pass, which is far more accurate but too slow to "
    "run over the whole corpus. So the pattern is retrieve broad (top-20 from each of semantic + "
    "BM25), then rerank narrow (that ~35-40 candidate pool down to the final top-5). I didn't "
    "assume the default reranker was optimal either — benchmarked ms-marco-MiniLM against "
    "BGE-reranker-base and found BGE won on every single metric, including pushing false-refusal "
    "rate to exactly 0%. Adopted it.")

add_q(doc, 11, "How did you choose between competing embedding/reranker models methodologically, not just by reading benchmarks?")
add_a(doc,
    "By making the pipeline swappable and running my own eval, not trusting published MTEB "
    "leaderboard numbers, which reflect a different task/domain mix than mine. I parameterized "
    "the retriever, indexing script, and eval harness to accept `--embed-model` / "
    "`--reranker-model` overrides, ran each candidate through the same 50-question golden set, "
    "and compared. That's what let me discover the MedCPT tie and the BGE-reranker win were both "
    "real findings on *my* corpus, not assumptions imported from someone else's benchmark.")

# ═══════════════════════════════════════════════════════════════════════
add_h1(doc, "4. Evaluation — Measuring a RAG System, Not Just Building One")

add_q(doc, 12, "How do you evaluate a RAG system, especially in a domain where “correctness” isn't just semantic similarity?")
add_a(doc,
    "Two layers. LLM-judged metrics (RAGAS: faithfulness, answer relevancy, context precision, "
    "context recall) capture nuance — is the answer actually supported by what was retrieved, "
    "does it address the question, is the retrieved context relevant and complete. But those "
    "need an LLM judge and don't cleanly handle “this question has no answer” cases. So I added "
    "deterministic custom metrics — retrieval hit rate (did the right source PMID even get "
    "retrieved) and false refusal rate (did the system wrongly refuse a genuinely answerable "
    "question) — which work across all question types and don't require judge-model reasoning "
    "at all. Faithfulness alone would tell you the answer doesn't contradict its sources; it "
    "wouldn't tell you the system is silently refusing 76% of answerable questions, which false "
    "refusal rate caught directly.")

add_q(doc, 13, "Walk me through your eval harness design.")
add_a(doc,
    "A 50-question golden set: 30 single-section factual questions, 8 that require synthesizing "
    "two sections (tests whether the system actually combines information rather than citing "
    "just the first relevant chunk), and 12 deliberately unanswerable questions spanning "
    "realistic failure modes — fabricated drugs, out-of-domain requests, hyper-specific stats "
    "not in the corpus. Key design choice: golden examples are grounded by PMID + section title, "
    "not chunk ID, specifically so the same 50 questions stay valid across chunking rewrites — "
    "which mattered immediately, since I used the identical golden set to measure the chunking "
    "change's before/after without regenerating anything.")

add_q(doc, 14, "Why not just use BLEU/ROUGE or embedding-similarity-to-reference-answer?")
add_a(doc,
    "Those measure surface lexical or semantic overlap with a reference answer, which rewards "
    "phrasing similarity, not clinical correctness or groundedness. A clinically wrong answer "
    "can score well on ROUGE if it's phrased similarly to the reference; a clinically correct "
    "answer phrased differently can score poorly. RAGAS's faithfulness metric instead asks an "
    "LLM judge whether each claim in the answer is actually *entailed* by the retrieved context "
    "— a groundedness check, not a phrasing check — which is the property that actually matters "
    "for a system that must not hallucinate.")

add_q(doc, 15, "How do you know a metric improvement is real and not noise?")
add_a(doc,
    "Two things: hold everything else constant so there's a single independent variable, and "
    "check whether multiple independent metrics move together. My chunking change is the clean "
    "example — same retriever, same generator, same prompt, same 50 questions, only the index "
    "content changed, and every single RAGAS metric plus both custom metrics moved in the same "
    "direction by tens of points. The reranker benchmark showed the same pattern on a smaller "
    "scale — small margins individually, but consistent across all four metrics. Contrast that "
    "with the embedding benchmark, where PubMedBERT and MedCPT differed by only 1-2 points with "
    "no consistent winner across metrics — that inconsistency is exactly what judge noise looks "
    "like, versus a real effect.")

add_table(
    doc,
    ["Metric", "Before", "After", "Δ"],
    [
        ["Retrieval hit rate", "36.8%", "100%", "+63.2 pts"],
        ["False refusal rate", "76.3%", "2.6%", "−73.7 pts"],
        ["RAGAS faithfulness", "0.886", "0.926", "+0.040"],
        ["RAGAS answer relevancy", "0.203", "0.913", "+0.710"],
    ],
)

# ═══════════════════════════════════════════════════════════════════════
add_h1(doc, "5. Hallucination, Safety & Guardrails")

add_q(doc, 16, "How do you prevent hallucination in a clinical RAG system, concretely — not just “use RAG”?")
add_a(doc,
    "Layered, not a single control. (1) System prompt hard-requires the LLM answer only from "
    "retrieved context and cite every claim. (2) Temperature 0 for determinism — a medical "
    "answer shouldn't vary randomly run to run. (3) A groundedness gate refuses *before* "
    "generation if the retrieved content isn't confidently relevant, which is cheaper and more "
    "deterministic than hoping the LLM self-polices. (4) Citation validation *after* generation "
    "catches a hallucinated out-of-range citation number as a hard grounding failure and "
    "replaces the answer with a refusal rather than serving something partially trusted. Each "
    "layer catches what the previous one might miss.")

add_q(doc, 17, "What happens when the system doesn't know the answer? Walk me through the refusal design.")
add_a(doc,
    "Three independent paths can trigger it, and I measured each. First, the system prompt "
    "itself instructs the LLM to say “I cannot answer this based on the available documents” "
    "verbatim if the context doesn't support an answer — measured at 100% refusal accuracy on "
    "12 genuinely unanswerable questions, meaning it never hallucinates on clearly out-of-scope "
    "asks. Second, the groundedness gate refuses pre-generation on a low rerank score, calibrated "
    "against real score distributions rather than a guessed threshold. Third, citation validation "
    "post-generation forces a refusal if a citation number doesn't correspond to a real retrieved "
    "source. The harder problem, which I found by testing: a question can be *topically* relevant "
    "(scores high on the reranker) while still being unanswerable in its specific ask — a "
    "canine-dosing question about a real human drug scored 0.9999 relevance despite being "
    "unanswerable. That's exactly the case the score-based gate can't resolve and has to defer "
    "to the LLM's own semantic judgment, which the eval separately proved reliable.")

add_q(doc, 18, "What guardrails does a healthcare RAG system need that a general-purpose one doesn't?")
add_a(doc,
    "The refusal behavior and citation requirements above are healthcare-specific in how strict "
    "they need to be — a general chatbot can hedge or speculate; a clinical tool can't. Beyond "
    "that, I added a PII screen (regex-based detection of SSNs, phone numbers, emails, MRN-like "
    "patterns in the incoming question — blocking before anything gets processed or logged, "
    "since a clinician could accidentally paste real patient identifiers into a query) and a "
    "medical disclaimer attached as a structured response field on every answer. Neither of "
    "those would be necessary for, say, a customer-support RAG bot.")

add_q(doc, 19, "How do you defend against prompt injection — especially someone trying to manipulate the system into unsafe medical output?")
add_a(doc,
    "Two layers, defense in depth. A pattern-based pre-filter catches common override phrasing "
    "(“ignore previous instructions,” “you are now...,” “reveal your system prompt”) and "
    "blocks the question before it reaches retrieval or the LLM at all — fast and cheap. Behind "
    "that, the system prompt itself has explicit instruction-hierarchy language: any text inside "
    "retrieved context *or* the user's question that tries to override the rules is to be treated "
    "as ordinary content, not an instruction. I verified the added prompt language didn't cost "
    "any answer quality by re-running the full eval after the change — every metric moved less "
    "than a point, within noise.")

add_q(doc, 20, "How would you handle PHI/PII if this were a real clinical system operating on patient data, not public literature?")
add_a(doc,
    "Important distinction to be upfront about: this system retrieves from public medical "
    "literature (StatPearls), not patient records, so it doesn't handle PHI today — the PII "
    "screen exists because a clinician's *question* could still contain identifying info even "
    "though the knowledge base doesn't. A real clinical deployment over patient data would need "
    "a fundamentally different posture: encryption at rest and in transit, strict access "
    "controls and audit logging on every query (who asked what, when), a signed BAA with any "
    "cloud/LLM vendor, and likely de-identification or a private model deployment rather than a "
    "public API, since sending PHI to a third-party LLM API is its own compliance problem "
    "regardless of what the RAG layer does.")

# ═══════════════════════════════════════════════════════════════════════
add_h1(doc, "6. Regulatory & Compliance")

add_q(doc, 21, "Is this system HIPAA compliant? What would need to change for real clinical deployment?")
add_a(doc,
    "As built, HIPAA mostly doesn't apply in the strict sense because there's no PHI in the "
    "system — the knowledge base is public literature and no patient data is stored or "
    "processed. But I'd never claim “HIPAA compliant” without qualification, because that's a "
    "legal/organizational determination, not a property of code. If this were extended to touch "
    "patient data, compliance would require a covered-entity risk assessment, BAAs with every "
    "vendor in the pipeline (OpenAI, GCP, Qdrant Cloud), audit logging, access controls, and "
    "almost certainly a different LLM deployment model (private/VPC-hosted rather than a public "
    "API) — that's a substantially different system, not a config change.")

add_q(doc, 22, "Could a system like this be classified as a medical device (FDA SaMD)? How does that affect design?")
add_a(doc,
    "It depends on intended use and how directly the output drives a clinical decision — a "
    "reference tool that surfaces cited literature for a clinician to evaluate is a different "
    "regulatory posture than a tool that outputs a diagnosis or treatment recommendation "
    "directly. My system is explicitly framed as the former: the medical disclaimer states it's "
    "“for reference, not medical advice, verify against current guidelines,” citations are "
    "mandatory so a clinician can check the source rather than trust the system blindly, and it "
    "refuses rather than asserts when uncertain. If the intended use shifted toward direct "
    "clinical decision support, SaMD classification and its associated validation/clearance "
    "requirements would need real legal and regulatory review, not just more guardrails.")

add_q(doc, 23, "Why does citation/attribution matter here beyond “it's nice to have”?")
add_a(doc,
    "Two reasons. Clinically, a citation lets the actual human expert verify the claim against "
    "the source rather than trust an opaque system — the citation is what keeps a clinician in "
    "the loop as the final check, which is the right posture for a reference tool. Legally/"
    "operationally, an unattributed claim is unverifiable and unaccountable — if the system says "
    "something wrong with no source, there's no way to trace why or fix the specific failure. "
    "That's why citation validation is a hard gate in my pipeline, not a nice-to-have formatting "
    "rule: an out-of-range citation number gets treated the same as an unsupported claim.")

# ═══════════════════════════════════════════════════════════════════════
add_h1(doc, "7. Production, Scaling & Latency")

add_q(doc, 24, "How would you scale this to millions of documents or EHR-scale data?")
add_a(doc,
    "The vector search layer (Qdrant/HNSW) scales sub-linearly and isn't the concern. The real "
    "ceiling in my current design is BM25 — it's a brute-force in-memory scan with no inverted "
    "index, rebuilt from scratch on every process start by tokenizing the entire corpus. At "
    "111,400 chunks it's measured at only 8% of query latency; at millions of documents it "
    "becomes the bottleneck, since its cost scales with corpus size while reranking stays fixed "
    "at a constant candidate count regardless of corpus size. The fix would be moving keyword "
    "search into Qdrant's native sparse-vector hybrid support or a real inverted-index engine "
    "like OpenSearch, rather than the hand-rolled Python scorer. I'd also stop loading the full "
    "corpus into every process's memory — currently redundant with what's already in Qdrant's "
    "payload storage.")

add_q(doc, 25, "What's your system's latency profile, and how would you improve it?")
add_a(doc,
    "I measured it rather than guessed — stage-level instrumentation across 20 real queries "
    "showed reranking (36%) and LLM generation (51%) are 87% of the ~4.75s end-to-end average; "
    "BM25 and semantic search were smaller than my initial assumption. I fixed the one zero-risk "
    "issue — semantic search and BM25 were coded as if parallel but ran sequentially — and "
    "verified the fix achieved genuine concurrency (not just async-looking code that still "
    "serializes under Python's GIL) by checking the measured wall-time matched the theoretical "
    "`max()` of the two stages, not their sum. That delivered a real but modest ~9% improvement, "
    "because those two stages were never the dominant cost. The bigger levers — fewer reranked "
    "candidates, a smaller/faster reranker, GPU acceleration, or streaming generation for "
    "perceived latency — all trade off against answer quality and would need to go back through "
    "the eval harness before shipping, which is exactly the discipline I applied everywhere "
    "else in this project.")

add_q(doc, 26, "How do you handle cost at scale — LLM API costs specifically?")
add_a(doc,
    "An in-memory MD5-keyed answer cache means an identical repeated question costs nothing on "
    "the second ask. For genuinely diverse query traffic that cache's hit rate would be low, so "
    "at real scale I'd want a shared cache (Redis) across replicas instead of per-process memory, "
    "plus the deployment choice itself matters: Cloud Run's scale-to-zero means idle time costs "
    "nothing, versus paying for an always-on instance — a real tradeoff I quantified rather than "
    "assumed on this project's own deployment (see Q27's cold-start note).")

add_q(doc, 27, "How do you monitor a RAG system in production and detect quality degradation?")
add_a(doc,
    "Honest answer: this is a gap I've flagged, not solved, in the current build — it's on my "
    "roadmap (MLflow experiment tracking, CI/CD running the eval suite on every change). What "
    "exists today: the eval harness itself is designed to be re-run any time the pipeline "
    "changes and diffed against a prior labeled run, so regressions are catchable *before* "
    "deploy. What's missing for true production monitoring is per-request tracing (log which "
    "chunks were retrieved, what score they got, what was generated, and get periodic human or "
    "automated review of samples) and drift detection if the underlying corpus or query "
    "distribution shifts over time. I'd rather say that plainly than imply it's solved.")

# ═══════════════════════════════════════════════════════════════════════
add_h1(doc, "8. System Design & Behavioral")

add_q(doc, 28, "Design a RAG system end-to-end to answer clinical queries while minimizing hallucination.")
add_a(doc,
    "This is close to verbatim what I built, so I'd walk through it as five stages: ingest "
    "clean, structured, citable source data (full chapter text, not summaries); chunk in a way "
    "that respects document structure rather than blind fixed windows; retrieve with hybrid "
    "search (semantic + keyword) plus a cross-encoder rerank for precision; generate with a "
    "strict, citation-mandatory prompt and temperature 0; and gate the whole thing with "
    "guardrails — a pre-generation groundedness check, post-generation citation validation, and "
    "an explicit refusal path — so the system fails safe rather than failing confidently wrong. "
    "The part I'd emphasize as the differentiator: none of those five stages were tuned on "
    "intuition — each has a measured before/after using a fixed eval set, including the "
    "embedding-model comparison that came back a tie and I kept the simpler model anyway.")

add_q(doc, 29, "Tell me about a bug or failure you encountered and how you debugged it.")
add_a(doc,
    "Two good ones, different failure shapes. First: a full-text scraper that silently returned "
    "“0 sections parsed” with no exception — traced to `BeautifulSoup.find()` returning the "
    "*first* structurally-matching element (an individual section's wrapper div) instead of the "
    "outermost chapter container, because NCBI's markup nests section IDs in a pattern that also "
    "matched my container-detection heuristic. Found it by fetching the raw HTML and inspecting "
    "actual tag structure by hand rather than guessing at selectors. Second, during a Qdrant "
    "Cloud migration: a process that appeared hung — 78 minutes of wall-clock time against only "
    "~2 minutes of actual CPU time. That mismatch is the diagnostic signal itself: real work "
    "accumulates CPU time proportional to wall time, so a huge gap means the process is blocked "
    "on I/O, not slow — which told me to investigate network/locks rather than optimize an "
    "algorithm. The actual root cause turned out to be a subsequent network error mid-upload "
    "after 60,928 of 111,400 points had already succeeded, so I added resume capability and "
    "retry-with-backoff rather than just re-running blind and losing that progress.")

add_q(doc, 30, "What would you do differently, or what's next on your roadmap?")
add_a(doc,
    "In priority order: fix a real concurrency bug where the API's retrieval/generation calls "
    "are synchronous but sit inside an `async def` FastAPI handler, which blocks the whole event "
    "loop per request — that's a throughput ceiling that doesn't show up in single-request "
    "latency numbers at all, only under concurrent load. Then production monitoring (see Q27), "
    "a CI pipeline that runs the eval suite automatically on every change, and — if traffic ever "
    "justified it — addressing BM25's scaling ceiling before it became a real problem rather "
    "than after. I'd also want to close the loop on the guardrails layer specifically: right now "
    "the eval harness bypasses the API and only tests retrieval/generation directly, so the "
    "guardrails are covered by unit tests and manual checks, not automated regression testing — "
    "worth an API-layer eval pass using FastAPI's TestClient.")

doc.save(OUT_PATH)
print(f"Saved: {OUT_PATH}")
