"""Evaluate retrieval variants and the baseline vs improved answering modes.

Usage:
    python scripts/evaluate.py                  # retrieval ablation + 15 questions x 2 modes
    python scripts/evaluate.py --no-llm        # retrieval ablation only (no model generation)
    python scripts/evaluate.py --mode improved # only one answering mode
    python scripts/evaluate.py --pace 0        # disable the default Groq free-tier pacing

Answer generation uses the configured hosted provider (Groq by default; set
GROQ_API_KEY). For Groq the script waits 9 s between answers, outside the timed
call, to stay under the free tier's 8,000 tokens/minute limit. The report is
rewritten after every answered question, so a run can be inspected while it is
still going. Output: reports/evaluation.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sootra.config import (  # noqa: E402
    BASELINE_SYSTEM_PROMPT,
    BASELINE_TOP_K,
    EMBED_MODEL,
    EVALUATION_PATH,
    HYBRID_CANDIDATES,
    IMPROVED_SYSTEM_PROMPT,
    IMPROVED_TOP_K,
    QUESTIONS_PATH,
    REFUSAL_TEXT,
    RERANK_MODEL,
    RRF_K,
    VARIANT_INFO,
)
from sootra.embeddings import Embedder, Reranker  # noqa: E402
from sootra.evaluation import (  # noqa: E402
    retrieval_scores,
    score_answer,
    summarize_answers,
    summarize_retrieval,
)
from sootra.index import SearchIndex  # noqa: E402
from sootra.llm import build_llm  # noqa: E402
from sootra.rag import RagPipeline  # noqa: E402

DELTA_KEYS = [
    "pass_rate_overall",
    "pass_rate_answerable",
    "pass_rate_unanswerable",
    "fact_coverage",
    "full_fact_coverage_rate",
    "cites_gold_rate",
    "citation_precision",
    "gold_doc_recall",
    "grounded_answer_rate",
    "abstention_rate",
    "mean_latency_ms",
    "median_latency_ms",
]


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="Sootra evaluation")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH))
    parser.add_argument("--out", default=str(EVALUATION_PATH))
    parser.add_argument("--mode", choices=["both", "baseline", "improved"], default="both")
    parser.add_argument(
        "--provider",
        default=None,
        help="groq | gemini | openai | auto (default: SOOTRA_LLM_PROVIDER or groq)",
    )
    parser.add_argument("--no-llm", action="store_true", help="retrieval ablation only")
    parser.add_argument("--skip-rerank", action="store_true", help="skip the cross-encoder variant")
    parser.add_argument("--limit", type=int, default=0, help="debug: only the first N questions")
    parser.add_argument(
        "--pace",
        type=float,
        default=None,
        help="seconds to wait between answers, outside the timed call (default: 9 for Groq free tier, 0 otherwise)",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    out_path = Path(args.out)
    question_data = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions = question_data["questions"]
    if args.limit:
        questions = questions[: args.limit]
    categories = dict(sorted(Counter(q["category"] for q in questions).items()))

    embedder = Embedder()
    baseline_index = SearchIndex.load("baseline")
    improved_index = SearchIndex.load("improved")

    report: dict = {
        "status": "running",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_seconds": None,
        "questions": {"total": len(questions), "categories": categories, "ids": [q["id"] for q in questions]},
        "settings": {
            "embedding_model": EMBED_MODEL,
            "rerank_model": None if args.skip_rerank else RERANK_MODEL,
            "llm_provider": None,
            "llm_model": None,
            "baseline_top_k": BASELINE_TOP_K,
            "improved_top_k": IMPROVED_TOP_K,
            "hybrid_candidates": HYBRID_CANDIDATES,
            "rrf_k": RRF_K,
            "refusal_text": REFUSAL_TEXT,
            "baseline_prompt": BASELINE_SYSTEM_PROMPT,
            "improved_prompt": IMPROVED_SYSTEM_PROMPT,
        },
        "retrieval_ablation": {"variants": {}},
        "answer_comparison": {},
    }

    reranker = None
    if not args.skip_rerank:
        reranker = Reranker()
    llm = None
    if not args.no_llm:
        llm = build_llm(args.provider)
        print(f"provider: {llm.info.label}", flush=True)
        report["provider"] = {"provider": llm.info.provider, "model": llm.info.model, "label": llm.info.label}
        report["settings"]["llm_provider"] = llm.info.provider
        report["settings"]["llm_model"] = llm.info.model

    # Groq's free tier allows 8,000 tokens/minute. Pacing calls keeps a 30-answer run
    # under that limit and measures real generation latency; the wait happens outside
    # the timed pipeline call. Pass --pace 0 to disable, or another value to override.
    pace = args.pace
    if pace is None:
        pace = 9.0 if (llm is not None and llm.info.provider == "groq") else 0.0
    report["settings"]["pace_seconds"] = pace if llm is not None else None
    if llm is not None and pace > 0:
        print(f"pacing: {pace:g}s between answers (outside the timed call)", flush=True)

    pipeline = RagPipeline(embedder, reranker, llm, baseline_index, improved_index)

    # ------------------------------------------------------------ retrieval ablation
    print("retrieval ablation ...", flush=True)
    answerable = [q for q in questions if not q["must_refuse"]]
    for variant, info in VARIANT_INFO.items():
        if variant == "hybrid_rerank" and reranker is None:
            continue
        rows = []
        for item in answerable:
            retrieved = pipeline.retrieve(item["question"], variant=variant)
            scored = retrieval_scores(item, [p.to_dict() for p in retrieved])
            rows.append(
                {
                    "question_id": item["id"],
                    "category": item["category"],
                    **scored,
                    "retrieved": [p.chunk.chunk_id for p in retrieved],
                    "retrieved_docs": [p.chunk.doc_id for p in retrieved],
                }
            )
        summary = summarize_retrieval(rows)
        report["retrieval_ablation"]["variants"][variant] = {
            "label": info["label"],
            "description": info["description"],
            "top_k": info["top_k"],
            "chunks": info["chunks"],
            "summary": summary,
            "per_question": rows,
        }
        print(
            f"  {variant:<18s} top_k={info['top_k']} fact_recall={summary['fact_recall']:.4f} "
            f"full_fact={summary['full_fact_recall_rate']:.4f} gold_doc_hit={summary['gold_doc_hit']:.4f} "
            f"all_gold={summary['all_gold_docs_hit_rate']:.4f} mrr={summary['mrr']:.4f}",
            flush=True,
        )
    write_report(out_path, report)

    # ------------------------------------------------------------ answering
    if not args.no_llm:
        modes = ["baseline", "improved"] if args.mode == "both" else [args.mode]
        for mode in modes:
            report["answer_comparison"][mode] = {"summary": None, "results": []}
        write_report(out_path, report)
        total_calls = len(modes) * len(questions)
        call = 0
        for mode in modes:
            print(f"\nanswering mode={mode} ({len(questions)} questions)", flush=True)
            for item in questions:
                if pace > 0 and call > 0:
                    time.sleep(pace)
                call += 1
                response = pipeline.answer(item["question"], mode=mode)
                score = score_answer(item, response)
                report["answer_comparison"][mode]["results"].append(
                    {
                        "question_id": item["id"],
                        "category": item["category"],
                        "label": item.get("label", ""),
                        "question": item["question"],
                        **score,
                        "response": response,
                    }
                )
                results = report["answer_comparison"][mode]["results"]
                report["answer_comparison"][mode]["summary"] = summarize_answers(
                    [_score_from_entry(entry) for entry in results]
                )
                report["runtime_seconds"] = round(time.perf_counter() - started, 1)
                write_report(out_path, report)
                flag = "PASS" if score["passed"] else "FAIL"
                print(
                    f"  [{call}/{total_calls}] {item['id']} {mode:<8s} {flag} "
                    f"refused={score['refused']} facts={score.get('facts_covered', '-')}/{score.get('facts_total', '-')} "
                    f"cites={score['citation_count']} latency={score['latency_ms']}ms",
                    flush=True,
                )
        b = report["answer_comparison"].get("baseline", {}).get("summary")
        i = report["answer_comparison"].get("improved", {}).get("summary")
        if b and i:
            report["answer_comparison"]["delta"] = {
                key: (
                    round(i[key] - b[key], 4)
                    if isinstance(i.get(key), (int, float)) and isinstance(b.get(key), (int, float))
                    else None
                )
                for key in DELTA_KEYS
            }
        for mode in modes:
            print(f"\n{mode} summary:", json.dumps(report["answer_comparison"][mode]["summary"], ensure_ascii=False), flush=True)
        if "delta" in report["answer_comparison"]:
            print("delta (improved - baseline):", json.dumps(report["answer_comparison"]["delta"], ensure_ascii=False), flush=True)

    report["status"] = "complete"
    report["runtime_seconds"] = round(time.perf_counter() - started, 1)
    report["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_report(out_path, report)
    print(f"\nwrote {out_path} in {report['runtime_seconds']}s", flush=True)


def _score_from_entry(entry: dict) -> dict:
    """Rebuild the score dict that summarize_answers expects from a stored result entry."""
    keys = [
        "answerable",
        "passed",
        "refused",
        "abstained",
        "fact_coverage",
        "facts_covered",
        "facts_total",
        "citation_count",
        "citations_outside_gold",
        "citation_precision",
        "cites_gold",
        "gold_doc_recall",
        "latency_ms",
        "llm_ms",
        "retrieval_ms",
    ]
    out = {key: entry[key] for key in keys if key in entry}
    out["answerable"] = bool(out.get("answerable"))
    if not out["answerable"]:
        out.setdefault("abstained", bool(entry.get("refused")))
        out.setdefault("citations_outside_gold", entry.get("citation_count", 0))
    else:
        out.setdefault("fact_coverage", 0.0)
        out.setdefault("facts_covered", 0)
        out.setdefault("facts_total", 0)
        out.setdefault("citation_precision", 0.0)
        out.setdefault("cites_gold", bool(entry.get("cited_in_gold", 0)))
        out.setdefault("gold_doc_recall", 0.0)
    return out


if __name__ == "__main__":
    main()
