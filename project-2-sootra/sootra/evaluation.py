"""Scoring helpers for the Sootra evaluation: retrieval metrics and answer checks."""

from __future__ import annotations

import re
import statistics

DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
QUOTES = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x00A0: " "}


def normalize_text(text: str) -> str:
    """Lowercase, normalise unicode dashes/quotes and collapse whitespace."""
    text = (text or "").translate(DASHES).translate(QUOTES).lower()
    return re.sub(r"\s+", " ", text).strip()


def fact_group_matches(answer: str, groups: list[list[str]]) -> list[bool]:
    normalized = normalize_text(answer)
    return [any(re.search(pattern, normalized) for pattern in alternatives) for alternatives in groups]


def excluded_matches(answer: str, patterns: list[str]) -> list[str]:
    """Return the must_exclude patterns (clear factual errors) that the answer contains."""
    normalized = normalize_text(answer)
    return [pattern for pattern in (patterns or []) if re.search(pattern, normalized)]


def answer_facts(answer: str, groups: list[list[str]], exclude: list[str] | None = None) -> dict:
    flags = fact_group_matches(answer, groups)
    excluded = excluded_matches(answer, exclude or [])
    return {
        "matched": flags,
        "covered": sum(1 for flag in flags if flag),
        "total": len(flags),
        "ratio": (sum(1 for flag in flags if flag) / len(flags)) if flags else 1.0,
        "all_covered": all(flags),
        "excluded": excluded,
        "clean": not excluded,
    }


def context_facts(retrieved: list[dict], groups: list[list[str]]) -> dict:
    if not groups:
        return {"matched": [], "covered": 0, "total": 0, "ratio": 1.0, "all_covered": True}
    chunk_texts = [normalize_text(item.get("text", "")) for item in retrieved]
    flags = [
        any(any(re.search(pattern, text) for pattern in alternatives) for text in chunk_texts)
        for alternatives in groups
    ]
    covered = sum(1 for flag in flags if flag)
    return {
        "matched": flags,
        "covered": covered,
        "total": len(flags),
        "ratio": covered / len(flags),
        "all_covered": covered == len(flags),
    }


def retrieval_scores(item: dict, retrieved: list[dict]) -> dict | None:
    """Retrieval metrics for one answerable question; None for unanswerable questions."""
    if item.get("must_refuse"):
        return None
    gold = set(item.get("gold_docs", []))
    docs = [chunk.get("doc_id") for chunk in retrieved]
    found_docs = {doc for doc in docs if doc in gold}
    doc_hit = (len(found_docs) / len(gold)) if gold else 0.0
    context = context_facts(retrieved, item.get("must_include", []))

    # Reciprocal rank of the first chunk that comes from a gold document AND carries a required fact.
    first_relevant_rank = None
    for rank, chunk in enumerate(retrieved, start=1):
        if chunk.get("doc_id") not in gold:
            continue
        text = normalize_text(chunk.get("text", ""))
        carries_fact = any(
            any(re.search(pattern, text) for pattern in alternatives)
            for alternatives in item.get("must_include", [])
        )
        if carries_fact:
            first_relevant_rank = rank
            break
    mrr = (1.0 / first_relevant_rank) if first_relevant_rank else 0.0
    return {
        "fact_recall": context["ratio"],
        "all_facts_in_context": context["all_covered"],
        "facts_in_context": context["covered"],
        "facts_total": context["total"],
        "gold_doc_hit": doc_hit,
        "all_gold_docs_hit": doc_hit >= 1.0,
        "reciprocal_rank": mrr,
        "first_relevant_rank": first_relevant_rank,
    }


def score_answer(item: dict, response: dict) -> dict:
    """Score a final chat response against one evaluation question."""
    answer = response.get("answer", "")
    citations = response.get("citations", [])
    refused = bool(response.get("refused"))
    timings = response.get("timings_ms", {})
    base = {
        "question_id": item["id"],
        "category": item.get("category"),
        "answerable": not item.get("must_refuse"),
        "refused": refused,
        "refusal_trigger": response.get("refusal_trigger"),
        "answer": answer,
        "raw_answer": response.get("raw_answer", ""),
        "latency_ms": timings.get("total"),
        "llm_ms": timings.get("llm"),
        "retrieval_ms": timings.get("retrieval"),
    }
    if item.get("must_refuse"):
        passed = refused and len(citations) == 0
        return {
            **base,
            "passed": passed,
            "abstained": refused,
            "citation_count": len(citations),
            "citations_outside_gold": len(citations),
        }

    gold = set(item.get("gold_docs", []))
    facts = answer_facts(answer, item.get("must_include", []), item.get("must_exclude", []))
    cited_docs = [c.get("doc_id") for c in citations]
    in_gold = sum(1 for doc in cited_docs if doc in gold)
    out_gold = len(cited_docs) - in_gold
    precision = (in_gold / len(cited_docs)) if cited_docs else 0.0
    gold_doc_recall = (len(set(cited_docs) & gold) / len(gold)) if gold else 0.0
    passed = (not refused) and facts["all_covered"] and facts["clean"] and len(citations) > 0 and out_gold == 0
    return {
        **base,
        "passed": passed,
        "fact_coverage": facts["ratio"],
        "facts_covered": facts["covered"],
        "facts_total": facts["total"],
        "facts_matched": facts["matched"],
        "excluded_matches": facts["excluded"],
        "contradiction_free": facts["clean"],
        "citation_count": len(citations),
        "cited_docs": cited_docs,
        "cited_in_gold": in_gold,
        "citations_outside_gold": out_gold,
        "citation_precision": precision,
        "cites_gold": in_gold > 0,
        "gold_doc_recall": gold_doc_recall,
    }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def summarize_answers(scores: list[dict]) -> dict:
    answerable = [s for s in scores if s["answerable"]]
    unanswerable = [s for s in scores if not s["answerable"]]
    summary: dict = {
        "n_total": len(scores),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "pass_rate_overall": _mean([1.0 if s["passed"] else 0.0 for s in scores]),
        "pass_rate_answerable": _mean([1.0 if s["passed"] else 0.0 for s in answerable]),
        "pass_rate_unanswerable": _mean([1.0 if s["passed"] else 0.0 for s in unanswerable]),
    }
    if answerable:
        summary.update(
            {
                "fact_coverage": _mean([s["fact_coverage"] for s in answerable]),
                "full_fact_coverage_rate": _mean([1.0 if s["facts_covered"] == s["facts_total"] else 0.0 for s in answerable]),
                "cites_gold_rate": _mean([1.0 if s["cites_gold"] else 0.0 for s in answerable]),
                "citation_precision": _mean([s["citation_precision"] for s in answerable]),
                "gold_doc_recall": _mean([s["gold_doc_recall"] for s in answerable]),
                "grounded_answer_rate": _mean([0.0 if s["refused"] else 1.0 for s in answerable]),
                "citations_per_answer": _mean([s["citation_count"] for s in answerable]),
            }
        )
    if unanswerable:
        summary.update(
            {
                "abstention_rate": _mean([1.0 if s["abstained"] else 0.0 for s in unanswerable]),
                "unanswerable_false_answers": sum(0 if s["abstained"] else 1 for s in unanswerable),
            }
        )
    total_latency = [s["latency_ms"] for s in scores if s.get("latency_ms") is not None]
    summary.update(
        {
            "mean_latency_ms": _mean(total_latency),
            "median_latency_ms": _median(total_latency),
            "mean_llm_ms": _mean([s["llm_ms"] for s in scores if s.get("llm_ms") is not None]),
            "mean_retrieval_ms": _mean([s["retrieval_ms"] for s in scores if s.get("retrieval_ms") is not None]),
        }
    )
    return summary


def summarize_retrieval(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "fact_recall": _mean([r["fact_recall"] for r in rows]),
        "full_fact_recall_rate": _mean([1.0 if r["all_facts_in_context"] else 0.0 for r in rows]),
        "gold_doc_hit": _mean([r["gold_doc_hit"] for r in rows]),
        "all_gold_docs_hit_rate": _mean([1.0 if r["all_gold_docs_hit"] else 0.0 for r in rows]),
        "mrr": _mean([r["reciprocal_rank"] for r in rows]),
    }
