"""
Section-aware parent-child chunking of StatPearls full-text chapters.
Replaces the original fixed-384-word-window chunker, which only ever
operated on the 250-word PubMed abstract (see PROGRESS.md Step 2d for why
that was a problem).

Design (see PROGRESS.md Step 9's chunking-strategy note for the corpus
stats and research that motivated this):

  Parent = a chapter section (e.g. "Etiology"), or a small run of adjacent
           sections merged together when individually too short to embed
           meaningfully on their own.
  Child  = the retrieval/embedding unit. Equal to the parent when the
           parent already fits the target chunk size; otherwise the parent
           is split into overlapping word-window children.

Every child chunk carries BOTH:
  "text"        - the child text (embedded + BM25-indexed) — small and
                   topically focused, for retrieval precision.
  "parent_text" - the full parent (section, or merged-section group) text
                   — shown to the generator, so the LLM gets full section
                   context instead of a boundary-straddling fragment.
For the common case (section already fits in one chunk), these are equal.

Falls back to chunking the abstract (old behavior) for the rare chapter
with no full_text_sections, so ingestion gaps don't silently drop data.

Run:
    python src/data_ingestion/chunk_statpearls.py
Output:
    data/chunks.jsonl
"""

import json
from pathlib import Path

INPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "statpearls"
OUTPUT    = Path(__file__).resolve().parents[2] / "data" / "chunks.jsonl"

CHUNK_TARGET_WORDS = 384   # ≈ 512 tokens — PubMedBERT's input limit
CHUNK_OVERLAP_WORDS = 37   # ≈ 50 tokens
MIN_GROUP_WORDS     = 100  # sections below this are merged into a neighbor

# A handful of sections run to 10,000+ words (verified real content, not a
# parsing bug — e.g. "Evaluation" in Prostate Cancer, or entire state opioid-
# prescribing guideline chapters). Handing the generator the FULL parent for
# every child of such a section would blow the context/cost budget. Past
# this cap, parent_text becomes a local window around the child instead of
# the whole group — still more context than the bare child chunk, but bounded.
PARENT_MAX_WORDS = 900
PARENT_PADDING   = 250    # words of extra context on each side, oversized groups only


def split_into_word_spans(words: list[str], target: int = CHUNK_TARGET_WORDS,
                           overlap: int = CHUNK_OVERLAP_WORDS) -> list[tuple[int, int]]:
    """Return (start, end) index spans over `words` as overlapping windows."""
    if len(words) <= target:
        return [(0, len(words))]

    spans = []
    start = 0
    while start < len(words):
        end = min(start + target, len(words))
        spans.append((start, end))
        if end >= len(words):
            break
        start += target - overlap
    return spans


def split_into_word_windows(text: str, target: int = CHUNK_TARGET_WORDS,
                             overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    """Text-in, text-out convenience wrapper (used by the abstract fallback,
    where there's no oversized-parent windowing to worry about)."""
    words = text.split()
    return [" ".join(words[s:e]) for s, e in split_into_word_spans(words, target, overlap)]


def build_parent_groups(sections: dict[str, str]) -> list[dict]:
    """
    Merge-forward pass: walk sections in document order, accumulating into a
    buffer until it reaches MIN_GROUP_WORDS, then flush as one parent group.
    This keeps tiny sections (e.g. a 3-word "Consultations" list) from being
    embedded alone with almost no context, without disturbing normally-sized
    sections, which flush immediately as their own group.
    """
    groups = []
    buf_titles: list[str] = []
    buf_texts: list[str] = []
    buf_words = 0

    items = list(sections.items())
    for i, (title, text) in enumerate(items):
        buf_titles.append(title)
        buf_texts.append(text)
        buf_words += len(text.split())

        is_last = (i == len(items) - 1)
        if buf_words >= MIN_GROUP_WORDS or is_last:
            groups.append({
                "section_titles": buf_titles,
                "text": "\n\n".join(
                    f"{t}: {tx}" if len(buf_titles) > 1 else tx
                    for t, tx in zip(buf_titles, buf_texts)
                ),
            })
            buf_titles, buf_texts, buf_words = [], [], 0

    return groups


def chunk_chapter(data: dict) -> list[dict]:
    pmid     = data.get("pmid", "")
    nbk_id   = data.get("nbk_id", "")
    title    = data.get("title", "")
    authors  = [a["name"] if isinstance(a, dict) else a for a in data.get("authors", [])]
    pub_date = data.get("pub_date", "")

    full_text_sections = data.get("full_text_sections") or {}

    if full_text_sections:
        groups = build_parent_groups(full_text_sections)
    else:
        # Fallback: no full text for this chapter — chunk the abstract instead
        # of dropping it, same word-window logic as the pre-rewrite chunker.
        abstract = (data.get("abstract") or "").strip()
        if not abstract:
            return []
        groups = [{"section_titles": [], "text": abstract}]

    result = []
    for group_idx, group in enumerate(groups):
        group_words = group["text"].split()
        spans = split_into_word_spans(group_words)
        group_fits = len(group_words) <= PARENT_MAX_WORDS

        for child_idx, (s, e) in enumerate(spans):
            child_text = f"{title}: " + " ".join(group_words[s:e])

            if group_fits:
                parent_text = f"{title}: {group['text']}"
            else:
                pad_start = max(0, s - PARENT_PADDING)
                pad_end = min(len(group_words), e + PARENT_PADDING)
                parent_text = f"{title}: " + " ".join(group_words[pad_start:pad_end])

            result.append({
                "chunk_id":        f"{pmid}_{group_idx}_{child_idx}",
                "pmid":            pmid,
                "nbk_id":          nbk_id,
                "title":           title,
                "text":            child_text,
                "parent_text":     parent_text,
                "section_titles":  group["section_titles"],
                "chunk_index":     child_idx,
                "total_chunks":    len(spans),
                "group_index":     group_idx,
                "total_groups":    len(groups),
                "authors":         authors,
                "pub_date":        pub_date,
            })

    return result


def main():
    json_files = sorted(f for f in INPUT_DIR.glob("*.json") if not f.name.startswith("_"))
    print(f"Found {len(json_files)} StatPearls chapters")
    print(f"Chunk target: {CHUNK_TARGET_WORDS} words | Overlap: {CHUNK_OVERLAP_WORDS} words | "
          f"Merge threshold: {MIN_GROUP_WORDS} words")
    print(f"Output: {OUTPUT}\n")

    total_chunks = 0
    skipped = 0
    split_groups = 0

    with OUTPUT.open("w") as out:
        for i, path in enumerate(json_files, 1):
            data = json.loads(path.read_text())
            chunks = chunk_chapter(data)
            if not chunks:
                skipped += 1
                continue
            for chunk in chunks:
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                if chunk["total_chunks"] > 1:
                    split_groups += 1
            total_chunks += len(chunks)

            if i % 1000 == 0:
                print(f"  Processed {i}/{len(json_files)} chapters — {total_chunks} chunks so far")

    print(f"\nDone.")
    print(f"  Chapters processed      : {len(json_files) - skipped}")
    print(f"  Chapters skipped        : {skipped}  (no full text or abstract)")
    print(f"  Total chunks saved      : {total_chunks}")
    print(f"  Chunks from split parents (oversized sections): {split_groups}")
    print(f"  Output file             : {OUTPUT}")


if __name__ == "__main__":
    main()
