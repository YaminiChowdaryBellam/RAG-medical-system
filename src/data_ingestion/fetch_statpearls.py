"""
Fetch FULL StatPearls chapter text from NCBI Bookshelf and save to data/statpearls/.

Why this rewrite:
    The previous version fetched only each chapter's short PubMed *abstract*
    (~250 words). The real chapter — Etiology, Pathophysiology, Evaluation,
    Treatment/Management, etc. — lives on the NCBI Bookshelf HTML page and is
    10-15x longer. This script fetches that full, section-structured text so the
    downstream chunker can do section-aware / parent-child chunking.

Two phases:
    Phase 1  (metadata, E-utilities, fast ~10 req/s with API key)
        esearch + efetch -> every chapter's pmid, nbk_id, title, authors,
        pub_date, section-title list, abstract, mesh_terms.
    Phase 2  (full text, polite HTML scrape ~2 req/s)
        For each chapter, download https://www.ncbi.nlm.nih.gov/books/<nbk_id>/
        and parse the body into {section_title: text}. Resume-safe.

Each saved data/statpearls/<pmid>.json gains:
    "full_text_sections": {"Introduction": "...", "Etiology": "...", ...}
    "full_text":          "<all kept sections concatenated>"
    "full_text_words":     <int>

Licensing:
    StatPearls is CC BY-NC-ND 4.0 — free to redistribute for NON-COMMERCIAL use
    with attribution and without altering the text. This script is for a
    personal, non-commercial research/demo project. Attribution (PMID, authors)
    is preserved in every record and surfaced as citations by the RAG system.

Usage:
    # 1. Confirm the HTML parser works on one chapter BEFORE the full crawl:
    python src/data_ingestion/fetch_statpearls.py --preview NBK430714

    # 2. Full run (metadata + full text, resume-safe):
    python src/data_ingestion/fetch_statpearls.py

    # Metadata only (skip the slow scrape):
    python src/data_ingestion/fetch_statpearls.py --metadata-only

    # Full text only (metadata already fetched):
    python src/data_ingestion/fetch_statpearls.py --fulltext-only

NCBI E-utilities limits: 3 req/s without key, 10 req/s with key.
Get a free key at https://www.ncbi.nlm.nih.gov/account/ and set NCBI_API_KEY.
"""

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

try:
    from bs4 import BeautifulSoup
except ImportError:
    sys.exit("Missing dependency: pip install beautifulsoup4 lxml")

# ── Config ──────────────────────────────────────────────────────────────────
BASE_URL      = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
BOOKSHELF_URL = "https://www.ncbi.nlm.nih.gov/books"
SEARCH_TERM   = "StatPearls[book]"
OUTPUT_DIR    = Path(__file__).resolve().parents[2] / "data" / "statpearls"
PROGRESS_FILE = OUTPUT_DIR / "_progress.json"            # metadata pass
FT_PROGRESS   = OUTPUT_DIR / "_fulltext_progress.json"   # full-text pass

# Identify ourselves to NCBI (E-utilities best practice).
TOOL_NAME = "rag-medical-system"
CONTACT_EMAIL = os.getenv("NCBI_EMAIL", "")
USER_AGENT = f"{TOOL_NAME} (non-commercial research; {CONTACT_EMAIL or 'no-contact'})"

# Sections that are navigation/boilerplate, not clinical content — dropped.
DROP_SECTIONS = {
    "references", "review questions", "continuing education activity",
    "disclosure", "figure", "media",
}


# ── E-utilities helpers ─────────────────────────────────────────────────────
def ncbi_get(endpoint: str, params: dict, retries: int = 3) -> requests.Response:
    params = {**params, "tool": TOOL_NAME}
    if CONTACT_EMAIL:
        params["email"] = CONTACT_EMAIL
    for attempt in range(retries):
        try:
            resp = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=30)
            resp.raise_for_status()
            return resp
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  Retry {attempt + 1}/{retries} after {wait}s — {e}")
            time.sleep(wait)


def get_all_pmids(api_key: str | None) -> list[str]:
    """Return all StatPearls PMIDs from NCBI PubMed."""
    params = {"db": "pubmed", "term": SEARCH_TERM, "retmax": 0, "retmode": "json"}
    if api_key:
        params["api_key"] = api_key

    resp = ncbi_get("esearch.fcgi", params)
    total = int(resp.json()["esearchresult"]["count"])
    print(f"Total StatPearls chapters on NCBI: {total}")

    pmids: list[str] = []
    batch = 10_000
    for start in range(0, total, batch):
        params.update({"retstart": start, "retmax": batch, "usehistory": "n"})
        resp = ncbi_get("esearch.fcgi", params)
        pmids.extend(resp.json()["esearchresult"]["idlist"])
        print(f"  Retrieved IDs {start + 1}-{min(start + batch, total)} / {total}")
        time.sleep(0.34 if not api_key else 0.11)
    return pmids


def parse_article(elem: ET.Element) -> dict:
    """Parse a PubmedBookArticle element (metadata + abstract)."""
    doc = elem.find("BookDocument")
    if doc is None:
        return {}

    pmid = doc.findtext("PMID", "")

    nbk_id = ""
    for aid in doc.findall("ArticleIdList/ArticleId"):
        if aid.get("IdType") == "bookaccession":
            nbk_id = aid.text or ""

    title_elem = doc.find("ArticleTitle")
    title = "".join(title_elem.itertext()) if title_elem is not None else ""

    abstract_parts = []
    for at in doc.findall("Abstract/AbstractText"):
        label = at.get("Label", "")
        text = "".join(at.itertext())
        abstract_parts.append(f"{label}: {text}" if label else text)
    abstract = "\n".join(abstract_parts)

    authors = []
    for author in doc.findall("AuthorList/Author"):
        last = author.findtext("LastName", "")
        fore = author.findtext("ForeName", "")
        affil = author.findtext("AffiliationInfo/Affiliation", "")
        name = f"{last}, {fore}".strip(", ")
        if name:
            authors.append({"name": name, "affiliation": affil})

    pub_date = ""
    pd = doc.find("Book/PubDate")
    if pd is not None:
        year = pd.findtext("Year", "")
        month = pd.findtext("Month", "")
        pub_date = f"{year}-{month}".strip("-")

    sections = [
        "".join(s.itertext())
        for s in doc.findall("Sections/Section/SectionTitle")
    ]

    mesh_terms = []
    book_data = elem.find("PubmedBookData")
    if book_data is not None:
        for mh in book_data.findall(".//MeshHeading"):
            dn = mh.findtext("DescriptorName", "")
            if dn:
                mesh_terms.append(dn)

    return {
        "pmid": pmid, "nbk_id": nbk_id, "title": title, "abstract": abstract,
        "authors": authors, "pub_date": pub_date, "sections": sections,
        "mesh_terms": mesh_terms,
    }


def fetch_metadata_batch(pmids: list[str], api_key: str | None) -> list[dict]:
    params = {"db": "pubmed", "id": ",".join(pmids),
              "retmode": "xml", "rettype": "abstract"}
    if api_key:
        params["api_key"] = api_key
    resp = ncbi_get("efetch.fcgi", params)
    root = ET.fromstring(resp.content)
    return [parse_article(a) for a in root.findall("PubmedBookArticle")]


# ── Full-text scrape + parse ────────────────────────────────────────────────
def fetch_fulltext_html(nbk_id: str, retries: int = 3) -> str:
    """Download a chapter's Bookshelf HTML page."""
    url = f"{BOOKSHELF_URL}/{nbk_id}/"
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"    Retry {attempt + 1}/{retries} after {wait}s — {e}")
            time.sleep(wait)


def _find_article_body(soup: BeautifulSoup):
    """
    Isolate the chapter body, trying several selectors so we're robust to
    Bookshelf markup variations. Returns a BeautifulSoup element.
    """
    for finder in (
        lambda: soup.find("div", class_="book-part"),
        lambda: soup.find("div", class_="body-content"),
        lambda: soup.find(id="maincontent"),
        # NOTE: section wrappers (e.g. <div id="article-23158.s1">) also match
        # an "id startswith article-" test, so this must stay last — it's a
        # fallback for markup variants that lack a body-content container.
        lambda: soup.find("div", attrs={"id": lambda x: x and x.startswith("article-")}),
    ):
        el = finder()
        if el is not None:
            return el
    return soup


def parse_fulltext(html: str, known_sections: list[str] | None = None) -> dict:
    """
    Parse chapter HTML into {section_title: body_text}.

    Strategy: isolate the article body, strip nav/reference noise, then walk
    heading tags (h2/h3) accumulating the paragraphs/lists/tables under each.
    known_sections (from metadata) is used only to validate/report coverage.
    """
    soup = BeautifulSoup(html, "html.parser")
    body = _find_article_body(soup)

    # Strip obvious noise.
    for sel in body.select(
        "script, style, nav, header, footer, .navbar, .sidebar, "
        ".ref-list, .references, .fm-sec, .half_rhythm .contrib-group, "
        ".book-nav, .jig-ncbismalladvsearch"
    ):
        sel.decompose()

    sections: dict[str, str] = {}
    current = None
    buf: list[str] = []

    def flush():
        if current and buf:
            text = "\n".join(buf).strip()
            if text and current.strip().lower() not in DROP_SECTIONS:
                sections[current.strip()] = text

    for el in body.find_all(["h2", "h3", "p", "ul", "ol", "table"]):
        if el.name in ("h2", "h3"):
            flush()
            current = el.get_text(" ", strip=True)
            buf = []
        else:
            text = el.get_text(" ", strip=True)
            if text:
                buf.append(text)
    flush()

    return sections


def build_fulltext_blob(sections: dict) -> str:
    """Concatenate kept sections into one text field (title-prefixed)."""
    return "\n\n".join(f"{title}: {text}" for title, text in sections.items())


# ── Progress helpers ────────────────────────────────────────────────────────
def load_progress(path: Path) -> set[str]:
    return set(json.loads(path.read_text())) if path.exists() else set()


def save_progress(path: Path, done: set[str]) -> None:
    path.write_text(json.dumps(sorted(done)))


# ── Phases ──────────────────────────────────────────────────────────────────
def run_metadata_pass(api_key, batch_size, delay):
    print("\n=== Phase 1: metadata (E-utilities) ===")
    all_pmids = get_all_pmids(api_key)
    done = load_progress(PROGRESS_FILE)
    remaining = [p for p in all_pmids if p not in done]
    print(f"  Total: {len(all_pmids)} | done: {len(done)} | remaining: {len(remaining)}")

    saved = errors = 0
    for i in range(0, len(remaining), batch_size):
        batch = remaining[i: i + batch_size]
        n = i // batch_size + 1
        total_batches = (len(remaining) + batch_size - 1) // batch_size
        print(f"  Batch {n}/{total_batches} ({len(batch)})...", end=" ", flush=True)
        try:
            for article in fetch_metadata_batch(batch, api_key):
                if not article.get("pmid"):
                    continue
                path = OUTPUT_DIR / f"{article['pmid']}.json"
                # Preserve any full_text already fetched on a prior run.
                if path.exists():
                    prev = json.loads(path.read_text())
                    for k in ("full_text_sections", "full_text", "full_text_words"):
                        if k in prev:
                            article[k] = prev[k]
                path.write_text(json.dumps(article, ensure_ascii=False, indent=2))
                done.add(article["pmid"])
                saved += 1
            save_progress(PROGRESS_FILE, done)
            print(f"ok (total {len(done)})")
        except Exception as e:
            errors += 1
            print(f"ERROR — {e}")
        time.sleep(delay)
    print(f"  Metadata done. Saved {saved}, errors {errors}.")


def run_fulltext_pass(ft_delay, limit=None):
    print("\n=== Phase 2: full text (Bookshelf HTML) ===")
    files = sorted(f for f in OUTPUT_DIR.glob("*.json") if not f.name.startswith("_"))
    ft_done = load_progress(FT_PROGRESS)

    todo = []
    for f in files:
        rec = json.loads(f.read_text())
        if rec.get("pmid") in ft_done and rec.get("full_text_sections"):
            continue
        if rec.get("nbk_id"):
            todo.append((f, rec))

    if limit:
        todo = todo[:limit]

    print(f"  Chapters needing full text: {len(todo)}")
    est_min = len(todo) * ft_delay / 60
    print(f"  Estimated time at {1/ft_delay:.1f} req/s: ~{est_min:.0f} min")

    ok = empty = errors = 0
    for j, (path, rec) in enumerate(todo, 1):
        nbk = rec["nbk_id"]
        try:
            html = fetch_fulltext_html(nbk)
            sections = parse_fulltext(html, rec.get("sections"))
            if not sections:
                empty += 1
                print(f"  [{j}/{len(todo)}] {nbk} — WARNING: 0 sections parsed")
            else:
                blob = build_fulltext_blob(sections)
                rec["full_text_sections"] = sections
                rec["full_text"] = blob
                rec["full_text_words"] = len(blob.split())
                path.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
                ft_done.add(rec["pmid"])
                ok += 1
                if j % 50 == 0 or j == 1:
                    print(f"  [{j}/{len(todo)}] {nbk} '{rec['title'][:40]}' "
                          f"— {len(sections)} sections, {rec['full_text_words']} words")
            if j % 50 == 0:
                save_progress(FT_PROGRESS, ft_done)
        except Exception as e:
            errors += 1
            print(f"  [{j}/{len(todo)}] {nbk} — ERROR: {e}")
        time.sleep(ft_delay)

    save_progress(FT_PROGRESS, ft_done)
    print(f"  Full text done. ok {ok}, empty {empty}, errors {errors}.")


def run_preview(nbk_id):
    """Fetch + parse ONE chapter and print a summary so we can verify the parser."""
    print(f"Preview: fetching {nbk_id} ...")
    html = fetch_fulltext_html(nbk_id)
    sections = parse_fulltext(html)
    print(f"\nParsed {len(sections)} sections:\n")
    total = 0
    for title, text in sections.items():
        wc = len(text.split())
        total += wc
        print(f"  • {title:<38} {wc:>5} words")
        print(f"      {text[:120].replace(chr(10),' ')}...")
    print(f"\nTotal kept: {total} words across {len(sections)} sections.")
    print("If the section titles and text look right, run the full crawl.")


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Fetch full StatPearls chapters from NCBI")
    ap.add_argument("--api-key", default=os.getenv("NCBI_API_KEY"))
    ap.add_argument("--batch-size", type=int, default=200, help="PMIDs per metadata request")
    ap.add_argument("--ft-delay", type=float, default=0.5,
                    help="Seconds between full-text page requests (politeness)")
    ap.add_argument("--preview", metavar="NBK_ID",
                    help="Fetch+parse one chapter and print a summary, then exit")
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--fulltext-only", action="store_true")
    ap.add_argument("--limit", type=int, help="Cap number of chapters processed (testing)")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.preview:
        run_preview(args.preview)
        return

    api_key = args.api_key
    delay = 0.11 if api_key else 0.34
    print("NCBI API key: " + ("yes (10 req/s)" if api_key else "no (3 req/s)"))
    if not CONTACT_EMAIL:
        print("Tip: set NCBI_EMAIL in .env — NCBI asks scrapers to identify a contact.")

    if not args.fulltext_only:
        run_metadata_pass(api_key, args.batch_size, delay)
    if not args.metadata_only:
        run_fulltext_pass(args.ft_delay, limit=args.limit)

    print(f"\nOutput: {OUTPUT_DIR}")
    print(f"Total chapter files: {len(list(OUTPUT_DIR.glob('*.json'))) - 2}")


if __name__ == "__main__":
    main()
