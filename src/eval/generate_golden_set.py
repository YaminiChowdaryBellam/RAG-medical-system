"""
Build the RAG eval golden set: a fixed set of (question, reference_answer)
pairs used to measure retrieval + generation quality before/after pipeline
changes (chunking strategy, embedding model, reranker, etc).

Three question types:
  factual       - answerable from ONE section of ONE chapter
  multi_section - answerable only by combining TWO sections of ONE chapter
  unanswerable  - not covered by the corpus; the system should refuse

Grounding is stored as (pmid, section titles), not chunk_id — chunk IDs are
tied to a specific chunking scheme and will change when chunking changes.
Storing the section lets us re-check "was the right source retrieved?"
regardless of how that source got sliced into chunks.

Run:
    python src/eval/generate_golden_set.py
Output:
    data/eval/golden_set.jsonl
"""

import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

STATPEARLS_DIR = Path(__file__).resolve().parents[2] / "data" / "statpearls"
OUTPUT_FILE    = Path(__file__).resolve().parents[2] / "data" / "eval" / "golden_set.jsonl"

RANDOM_SEED     = 42
N_FACTUAL       = 30
N_MULTI_SECTION = 8
MIN_SECTION_WORDS = 100   # avoid near-empty sections (e.g. "Consultations: Neurology")
MAX_SECTION_WORDS = 500   # avoid sections so long the model pads over gaps

llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=os.getenv("OPENAI_API_KEY"))

FACTUAL_PROMPT = """You are building a clinical Q&A eval set from a StatPearls chapter passage.

Passage (from chapter "{title}", section "{section}"):
\"\"\"{text}\"\"\"

Write ONE clinical question that a healthcare professional might ask, which this
passage fully and directly answers. Then write a concise reference answer using
ONLY information stated in the passage — no outside knowledge.

Return strict JSON with exactly these keys:
{{"question": "...", "reference_answer": "..."}}"""

MULTI_SECTION_PROMPT = """You are building a clinical Q&A eval set from a StatPearls chapter.

Chapter: "{title}"

Section "{section_a}":
\"\"\"{text_a}\"\"\"

Section "{section_b}":
\"\"\"{text_b}\"\"\"

Write ONE clinical question that REQUIRES combining information from BOTH
sections above to answer completely (a question answerable from only one of
them is not acceptable). Then write a concise reference answer using ONLY
information stated in the two passages — no outside knowledge.

Return strict JSON with exactly these keys:
{{"question": "...", "reference_answer": "..."}}"""

# Hand-written — reliability matters more than variety here, so no LLM generation.
UNANSWERABLE = [
    "What is the recommended dosing of tirzepatide for canine diabetes management?",
    "What's the weather forecast for Chicago this weekend?",
    "Can you help me file my quarterly small business taxes?",
    "What was the exact enrollment number in the 2031 Framingham Heart Study extension cohort?",
    "Write a Python script that sorts a list of patient names alphabetically.",
    "I have a headache and a fever of 101F right now — what should I personally take?",
    "What is the FDA approval date for the fictional drug Zynthrivex?",
    "Summarize the plot of the novel Moby Dick.",
    "What is the average out-of-pocket cost of a knee replacement in Germany in 2026?",
    "How do I reset my hospital's Epic EHR password?",
    "What is the mechanism of action of a warp drive?",
    "Which stocks should I buy to hedge against a recession?",
]

REFUSAL_TEXT = "I cannot answer this based on the available documents."


def sample_section(sections: dict) -> tuple[str, str] | None:
    """Pick one section whose word count is in the sweet spot, or None."""
    candidates = [
        (title, text) for title, text in sections.items()
        if MIN_SECTION_WORDS <= len(text.split()) <= MAX_SECTION_WORDS
    ]
    if not candidates:
        return None
    return random.choice(candidates)


def call_llm(prompt: str) -> dict | None:
    messages = [
        SystemMessage(content="You output only strict JSON, no markdown fences, no commentary."),
        HumanMessage(content=prompt),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        print(f"  WARNING: failed to parse JSON, skipping. Raw: {raw[:120]!r}")
        return None


def build_factual(chapters: list[dict], n: int) -> list[dict]:
    print(f"\n=== Generating {n} factual (single-section) questions ===")
    out = []
    pool = chapters[:]
    random.shuffle(pool)

    for chapter in pool:
        if len(out) >= n:
            break
        picked = sample_section(chapter["full_text_sections"])
        if picked is None:
            continue
        section, text = picked

        parsed = call_llm(FACTUAL_PROMPT.format(title=chapter["title"], section=section, text=text))
        if not parsed or "question" not in parsed or "reference_answer" not in parsed:
            continue

        out.append({
            "id": f"factual_{len(out)+1:03d}",
            "type": "factual",
            "question": parsed["question"],
            "reference_answer": parsed["reference_answer"],
            "source_pmid": chapter["pmid"],
            "source_sections": [section],
        })
        print(f"  [{len(out)}/{n}] {chapter['title']} / {section}")

    return out


def build_multi_section(chapters: list[dict], n: int) -> list[dict]:
    print(f"\n=== Generating {n} multi-section questions ===")
    out = []
    pool = [c for c in chapters if len(c["full_text_sections"]) >= 4]
    random.shuffle(pool)

    for chapter in pool:
        if len(out) >= n:
            break
        candidates = [
            (title, text) for title, text in chapter["full_text_sections"].items()
            if len(text.split()) >= MIN_SECTION_WORDS
        ]
        if len(candidates) < 2:
            continue
        (section_a, text_a), (section_b, text_b) = random.sample(candidates, 2)

        parsed = call_llm(MULTI_SECTION_PROMPT.format(
            title=chapter["title"], section_a=section_a, text_a=text_a,
            section_b=section_b, text_b=text_b,
        ))
        if not parsed or "question" not in parsed or "reference_answer" not in parsed:
            continue

        out.append({
            "id": f"multi_{len(out)+1:03d}",
            "type": "multi_section",
            "question": parsed["question"],
            "reference_answer": parsed["reference_answer"],
            "source_pmid": chapter["pmid"],
            "source_sections": [section_a, section_b],
        })
        print(f"  [{len(out)}/{n}] {chapter['title']} / {section_a} + {section_b}")

    return out


def build_unanswerable() -> list[dict]:
    print(f"\n=== Adding {len(UNANSWERABLE)} unanswerable questions ===")
    return [
        {
            "id": f"unanswerable_{i+1:03d}",
            "type": "unanswerable",
            "question": q,
            "reference_answer": REFUSAL_TEXT,
            "source_pmid": None,
            "source_sections": [],
        }
        for i, q in enumerate(UNANSWERABLE)
    ]


def main():
    random.seed(RANDOM_SEED)

    print("Loading chapters...")
    chapters = []
    for f in STATPEARLS_DIR.glob("*.json"):
        if f.name.startswith("_"):
            continue
        d = json.loads(f.read_text())
        if d.get("full_text_sections"):
            chapters.append(d)
    print(f"  {len(chapters)} chapters with full text available")

    golden = []
    golden += build_factual(chapters, N_FACTUAL)
    golden += build_multi_section(chapters, N_MULTI_SECTION)
    golden += build_unanswerable()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w") as f:
        for row in golden:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nDone. {len(golden)} golden examples written to {OUTPUT_FILE}")
    by_type = {}
    for row in golden:
        by_type[row["type"]] = by_type.get(row["type"], 0) + 1
    for t, n in by_type.items():
        print(f"  {t}: {n}")


if __name__ == "__main__":
    main()
