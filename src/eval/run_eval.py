"""
RAG eval harness — runs the full pipeline (retrieval.py + generator.py)
against data/eval/golden_set.jsonl and scores it two ways:

  1. RAGAS (answerable questions only: factual + multi_section)
       faithfulness       - is the answer supported by the retrieved chunks?
       answer_relevancy   - does the answer actually address the question?
       context_precision  - are the retrieved chunks relevant to the question?
       context_recall     - do the retrieved chunks cover the reference answer?

  2. Custom, chunking-agnostic metrics (all question types)
       retrieval_hit_rate - did a chunk from the ground-truth PMID(s) make the
                             top-5? (checked by PMID, not chunk_id, so this
                             stays valid across chunking-strategy changes)
       refusal_accuracy   - for unanswerable questions, did the system
                             correctly refuse instead of hallucinating?

Every change to chunking/embeddings/reranking/prompting should be measured
by re-running this script with a new --label and comparing the saved reports
in data/eval/results/.

Run:
    python src/eval/run_eval.py --label baseline_fixed_window
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `import retrieval, generator` works

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from generator import MedicalGenerator, REFUSAL_TEXT  # noqa: E402
from retrieval import MedicalRetriever          # noqa: E402

from langchain_openai import ChatOpenAI, OpenAIEmbeddings   # noqa: E402
from ragas import EvaluationDataset, SingleTurnSample, evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper                # noqa: E402
from ragas.run_config import RunConfig                    # noqa: E402
from ragas.metrics import (                               # noqa: E402
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

GOLDEN_SET  = Path(__file__).resolve().parents[2] / "data" / "eval" / "golden_set.jsonl"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "eval" / "results"

REFUSAL_MARKER = REFUSAL_TEXT.lower()


def load_golden_set(path: Path = GOLDEN_SET) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def retrieval_hit(retrieved_chunks: list[dict], source_pmids: set[str]) -> bool:
    """True if any retrieved chunk belongs to one of the ground-truth PMIDs."""
    if not source_pmids:
        return False
    return any(c["pmid"] in source_pmids for c in retrieved_chunks)


def run_pipeline(golden: list[dict], retriever: MedicalRetriever, generator: MedicalGenerator) -> list[dict]:
    print(f"\n=== Running pipeline on {len(golden)} golden questions ===")
    rows = []
    for i, item in enumerate(golden, 1):
        chunks = retriever.retrieve(item["question"])
        result = generator.generate(item["question"], chunks)

        source_pmids = {item["source_pmid"]} if item.get("source_pmid") else set()
        rows.append({
            **item,
            "answer": result["answer"],
            "retrieved_contexts": [c["text"] for c in chunks],
            "retrieved_pmids": [c["pmid"] for c in chunks],
            "retrieval_hit": retrieval_hit(chunks, source_pmids),
            "refused": REFUSAL_MARKER in result["answer"].lower(),
        })
        if i % 10 == 0 or i == len(golden):
            print(f"  [{i}/{len(golden)}] done")
    return rows


def run_ragas(rows: list[dict]) -> dict[str, dict]:
    """RAGAS metrics on answerable questions only. Returns {row_id: {metric: score}}."""
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    print(f"\n=== Running RAGAS on {len(answerable)} answerable questions ===")

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["retrieved_contexts"],
            reference=r["reference_answer"],
        )
        for r in answerable
    ]
    dataset = EvaluationDataset(samples=samples)

    judge_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o", temperature=0))
    judge_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    # Low max_workers — this account's gpt-4o tier caps at 30K TPM, and RAGAS's
    # default concurrency (16 workers) floods it, causing cascading timeouts
    # rather than clean rate-limit backoff.
    run_config = RunConfig(max_workers=3, timeout=300, max_wait=90)

    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(llm=judge_llm),
            AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
            ContextPrecision(llm=judge_llm),
            ContextRecall(llm=judge_llm),
        ],
        run_config=run_config,
    )
    df = result.to_pandas()

    per_row = {}
    for row, (_, scored) in zip(answerable, df.iterrows()):
        per_row[row["id"]] = {
            "faithfulness":      float(scored["faithfulness"]) if scored["faithfulness"] == scored["faithfulness"] else None,
            "answer_relevancy":  float(scored["answer_relevancy"]) if scored["answer_relevancy"] == scored["answer_relevancy"] else None,
            "context_precision": float(scored["context_precision"]) if scored["context_precision"] == scored["context_precision"] else None,
            "context_recall":    float(scored["context_recall"]) if scored["context_recall"] == scored["context_recall"] else None,
        }
    return per_row


def summarize(rows: list[dict], ragas_scores: dict[str, dict]) -> dict:
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    ragas_means = {}
    for metric in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        ragas_means[metric] = mean(ragas_scores.get(r["id"], {}).get(metric) for r in answerable)

    return {
        "n_total":              len(rows),
        "n_answerable":         len(answerable),
        "n_unanswerable":       len(unanswerable),
        "retrieval_hit_rate":   mean(1.0 if r["retrieval_hit"] else 0.0 for r in answerable),
        "refusal_accuracy":     mean(1.0 if r["refused"] else 0.0 for r in unanswerable),
        "false_refusal_rate":   mean(1.0 if r["refused"] else 0.0 for r in answerable),
        **{f"ragas_{k}": v for k, v in ragas_means.items()},
    }


def main():
    ap = argparse.ArgumentParser(description="Run the RAG eval harness")
    ap.add_argument("--label", required=True, help="Name for this run, e.g. baseline_fixed_window")
    ap.add_argument("--skip-ragas", action="store_true", help="Skip RAGAS scoring (faster, retrieval-only smoke test)")
    ap.add_argument("--limit", type=int, help="Cap number of golden examples processed (testing)")
    ap.add_argument("--golden-set", type=Path, default=GOLDEN_SET, help="Override path to golden set (testing)")
    ap.add_argument("--embed-model", help="Override embedding model (benchmarking)")
    ap.add_argument("--query-embed-model", help="Override query-side embedding model, for "
                     "asymmetric dual-encoders like MedCPT (benchmarking)")
    ap.add_argument("--reranker-model", help="Override reranker model (benchmarking)")
    ap.add_argument("--collection", help="Override Qdrant collection name (benchmarking)")
    args = ap.parse_args()

    golden = load_golden_set(args.golden_set)
    if args.limit:
        golden = golden[: args.limit]
    print(f"Loaded {len(golden)} golden examples from {GOLDEN_SET}")

    retriever_kwargs = {
        k: v for k, v in {
            "embed_model":       args.embed_model,
            "query_embed_model": args.query_embed_model,
            "reranker_model":    args.reranker_model,
            "collection_name":   args.collection,
        }.items() if v is not None
    }
    retriever = MedicalRetriever(**retriever_kwargs)
    generator = MedicalGenerator()

    start = time.time()
    try:
        rows = run_pipeline(golden, retriever, generator)
    finally:
        retriever.qdrant.close()

    ragas_scores = {} if args.skip_ragas else run_ragas(rows)
    summary = summarize(rows, ragas_scores)
    summary["label"] = args.label
    summary["timestamp"] = datetime.now(timezone.utc).isoformat()
    summary["elapsed_sec"] = round(time.time() - start, 1)

    for row in rows:
        row["ragas"] = ragas_scores.get(row["id"], {})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"{ts}_{args.label}.json"
    out_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))

    print(f"\n{'='*60}")
    print(f"RESULTS — {args.label}")
    print(f"{'='*60}")
    for k, v in summary.items():
        print(f"  {k:22s}: {v}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
