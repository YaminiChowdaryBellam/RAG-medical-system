"""
Stage-level latency benchmark — answers "where does query latency actually
go?" with real numbers instead of guessing. Runs a sample of real queries
through the live retriever/generator and records per-stage timing
(embedding, Qdrant search, BM25, RRF merge, reranking, LLM generation).

Companion to run_eval.py (which measures answer QUALITY) — this measures
SPEED. Same before/after pattern: re-run after a latency fix with a new
--label and diff the two saved reports.

Run:
    python src/eval/benchmark_latency.py --label baseline --n 20
"""

import argparse
import json
import statistics as st
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Must run before importing retrieval — see api.py for why (module-level
# env var reads at import time).
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from generator import MedicalGenerator  # noqa: E402
from retrieval import MedicalRetriever  # noqa: E402

GOLDEN_SET  = Path(__file__).resolve().parents[2] / "data" / "eval" / "golden_set.jsonl"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "eval" / "results"


def summarize(values: list[float]) -> dict:
    if not values:
        return {}
    values = sorted(values)
    return {
        "mean":   round(st.mean(values), 1),
        "median": round(st.median(values), 1),
        "p90":    round(values[min(int(len(values) * 0.9), len(values) - 1)], 1),
        "max":    round(values[-1], 1),
        "min":    round(values[0], 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark per-stage retrieval + generation latency")
    ap.add_argument("--label", required=True, help="Name for this run, e.g. baseline")
    ap.add_argument("--n", type=int, default=20, help="Number of golden questions to sample")
    ap.add_argument("--skip-generation", action="store_true",
                     help="Only benchmark retrieval, skip the LLM call (faster, no API cost)")
    args = ap.parse_args()

    golden = [json.loads(l) for l in GOLDEN_SET.open()]
    # Mix of answerable + unanswerable so we see both the full pipeline cost
    # and the groundedness-gate-only cost (retrieval without generation).
    answerable = [g for g in golden if g["type"] != "unanswerable"][: max(args.n - 4, 1)]
    unanswerable = [g for g in golden if g["type"] == "unanswerable"][:4]
    sample = answerable + unanswerable

    print(f"Benchmarking {len(sample)} queries ({len(answerable)} answerable, {len(unanswerable)} unanswerable)")

    retriever = MedicalRetriever()
    generator = None if args.skip_generation else MedicalGenerator()

    rows = []
    try:
        for i, item in enumerate(sample, 1):
            t_total_start = time.perf_counter()
            chunks = retriever.retrieve(item["question"])
            row = {**retriever.last_timings, "type": item["type"]}

            if generator is not None:
                generator.generate(item["question"], chunks)
                row["llm_call_ms"] = generator.last_llm_call_ms
            row["end_to_end_ms"] = (time.perf_counter() - t_total_start) * 1000

            rows.append(row)
            print(f"  [{i}/{len(sample)}] total={row['total_ms']:.0f}ms "
                  f"(semantic={row['semantic_search_ms']:.0f} bm25={row['bm25_search_ms']:.0f} "
                  f"rerank={row['rerank_ms']:.0f}"
                  + (f" llm={row['llm_call_ms']:.0f}" if generator else "") + ")")
    finally:
        retriever.qdrant.close()

    stage_keys = ["semantic_search_ms", "bm25_search_ms", "rrf_merge_ms", "rerank_ms", "total_ms"]
    if generator is not None:
        stage_keys += ["llm_call_ms", "end_to_end_ms"]

    summary = {k: summarize([r[k] for r in rows if k in r]) for k in stage_keys}
    summary["n_queries"] = len(rows)
    summary["label"] = args.label
    summary["timestamp"] = datetime.now(timezone.utc).isoformat()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"{ts}_latency_{args.label}.json"
    out_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))

    print(f"\n{'='*70}")
    print(f"LATENCY SUMMARY — {args.label}  (n={len(rows)})")
    print(f"{'='*70}")
    print(f"{'stage':<22}{'mean':>8}{'median':>8}{'p90':>8}{'max':>8}   (ms)")
    for k in stage_keys:
        s = summary[k]
        if not s:
            continue
        print(f"{k:<22}{s['mean']:>8}{s['median']:>8}{s['p90']:>8}{s['max']:>8}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
