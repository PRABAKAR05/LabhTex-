"""Retrieval-augmented answering: retrieval variants, prompts, citations and guardrails.

Two answering modes are exposed:

    baseline  fixed-size chunks -> dense top-4 -> simple prompt -> raw answer
    improved  section-aware chunks -> dense + BM25 fused with RRF -> top-6 ->
              constrained prompt -> citation guardrail

The improved pipeline checks every draft before it is returned:

  1. The model may refuse ("the documents do not contain enough information").
  2. If the model cited passages, the labels must exist in the retrieved set;
     unknown labels are removed.
  3. If the model forgot to cite, Sootra tries an extractive attribution fallback:
     every factual sentence must share a large share of its content words with
     the retrieved passages. Strongly supported answers get the matching source
     labels appended; anything weaker becomes the canonical insufficiency message
     (the guardrail fails closed).
"""

from __future__ import annotations

import re
import time

from sootra.bm25 import STOPWORDS
from sootra.config import (
    BASELINE_SYSTEM_PROMPT,
    BASELINE_TOP_K,
    HYBRID_CANDIDATES,
    IMPROVED_SYSTEM_PROMPT,
    IMPROVED_TOP_K,
    MAX_QUESTION_CHARS,
    REFUSAL_TEXT,
    RRF_K,
    VARIANT_INFO,
)
from sootra.index import ScoredChunk, SearchIndex
from sootra.llm import BaseLLM, LLMInfo

CITATION_RE = re.compile(r"\[\s*[Ss]?(\d{1,2}(?:\s*[,;]\s*[Ss]?\d{1,2})*)\s*\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
ATTRIBUTION_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
ATTRIBUTION_MIN_COVERAGE = 0.45
ATTRIBUTION_MARGIN = 0.12
# An explicitly cited draft still needs a real statement: a bare label or a lone
# token such as "[1] 1000000" is not an answer and fails closed.
MIN_CITED_ANSWER_TOKENS = 2
ATTRIBUTION_EXTRA_STOPWORDS = frozenset(
    "must should can could may might also only if when then than this that these those there here according "
    "answer source sources passage passages question document documents following".split()
)
ATTRIBUTION_STOPWORDS = frozenset(STOPWORDS) | ATTRIBUTION_EXTRA_STOPWORDS

REFUSAL_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"do(?:es)? not contain enough information",
        r"not contain (?:enough|sufficient) information",
        r"(?:insufficient|not enough) information (?:is )?(?:available|provided|given|in the (?:available )?(?:documents|passages|context))",
        r"no (?:relevant )?information (?:is )?(?:available|provided|given|found)",
        r"(?:do|does) not (?:mention|contain|include|provide|cover|specify)",
        r"not (?:mentioned|covered|provided|included|specified|stated|found) in the (?:available |provided )?(?:documents|passages|context|texts?)",
        r"cannot (?:find|answer|determine)",
        r"can't (?:find|answer|determine)",
        r"i (?:do not|don't) know",
        r"unable to (?:answer|find|determine)",
        r"afraid i (?:cannot|can't)",
        r"outside (?:the )?(?:scope|context)",
        r"not enough (?:context|information)",
    ]
]


def detect_refusal(text: str) -> bool:
    """True when the text is the canonical refusal or says the documents lack the answer."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    lowered = re.sub(r"\s+", " ", stripped).lower()
    if lowered == REFUSAL_TEXT.lower():
        return True
    return any(pattern.search(stripped) for pattern in REFUSAL_PATTERNS)


def _citation_numbers(group: str) -> list[int]:
    numbers: list[int] = []
    for part in re.split(r"[,;]", group):
        digits = re.sub(r"[^\d]", "", part)
        if digits:
            numbers.append(int(digits))
    return numbers


def extract_citations(text: str, max_n: int | None = None) -> tuple[list[int], list[int]]:
    """Return (valid, invalid) passage numbers mentioned in square brackets, in order."""
    valid: list[int] = []
    invalid: list[int] = []
    for match in CITATION_RE.finditer(text or ""):
        for number in _citation_numbers(match.group(1)):
            if max_n is not None and not (1 <= number <= max_n):
                if number not in invalid:
                    invalid.append(number)
            elif number not in valid:
                valid.append(number)
    return valid, invalid


def sanitize_citations(text: str, max_n: int) -> tuple[str, list[int], list[int]]:
    """Drop out-of-range citation labels, keep valid ones and tidy punctuation left behind."""
    valid: list[int] = []
    dropped: list[int] = []

    def replace(match: re.Match) -> str:
        keep: list[int] = []
        for number in _citation_numbers(match.group(1)):
            if 1 <= number <= max_n:
                if number not in keep:
                    keep.append(number)
                if number not in valid:
                    valid.append(number)
            elif number not in dropped:
                dropped.append(number)
        if not keep:
            return ""
        prefix = "S" if "s" in match.group(0).lower() else ""
        return "[" + ", ".join(f"{prefix}{n}" for n in keep) + "]"

    cleaned = CITATION_RE.sub(replace, text or "")
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), valid, dropped


# --------------------------------------------------------------------------- attribution
def content_tokens(text: str) -> set[str]:
    return {token for token in ATTRIBUTION_TOKEN_RE.findall((text or "").lower()) if token not in ATTRIBUTION_STOPWORDS}


def attribute_answer(
    answer: str,
    passages: list[ScoredChunk],
    min_coverage: float = ATTRIBUTION_MIN_COVERAGE,
    margin: float = ATTRIBUTION_MARGIN,
) -> dict:
    """Extractive attribution fallback for answers that carry no citation labels.

    Every sentence with at least three content words must be supported by at least
    one retrieved passage: the share of the sentence's content words that appear
    in the passage must reach `min_coverage`. Passages within `margin` of the best
    support are all cited. Returns a verdict with the supporting passage ranks.
    """
    passage_tokens = {p.rank: content_tokens(p.chunk.embed_text) for p in passages}
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(answer or "") if s.strip()]
    rows: list[dict] = []
    supported_ranks: set[int] = set()
    factual_sentences = 0
    for sentence in sentences:
        tokens = content_tokens(sentence)
        if len(tokens) < 3:
            continue
        factual_sentences += 1
        coverage = {
            rank: (len(tokens & passage_tokens[rank]) / len(tokens)) if tokens else 0.0
            for rank in passage_tokens
        }
        best_rank = max(coverage, key=lambda rank: (coverage[rank], -rank))
        best = coverage[best_rank]
        chosen: list[int] = []
        if best >= min_coverage:
            cutoff = max(min_coverage, best - margin)
            chosen = sorted(rank for rank, value in coverage.items() if value >= cutoff)
            supported_ranks.update(chosen)
        rows.append(
            {
                "sentence": sentence,
                "best_rank": best_rank,
                "best_coverage": round(best, 3),
                "chosen": chosen,
                "supported": bool(chosen),
            }
        )
    supported = factual_sentences > 0 and all(row["supported"] for row in rows)
    return {
        "supported": supported,
        "ranks": sorted(supported_ranks) if supported else [],
        "sentences": rows,
        "factual_sentences": factual_sentences,
    }


# --------------------------------------------------------------------------- prompts
def format_context(passages: list[ScoredChunk], improved: bool) -> str:
    blocks: list[str] = []
    for passage in passages:
        chunk = passage.chunk
        if improved:
            location = f" — {chunk.section_path}" if chunk.section_path else ""
            blocks.append(f"[S{passage.rank}] {chunk.doc_title}{location}: {chunk.text}")
        else:
            blocks.append(f"[{passage.rank}] {chunk.doc_title}: {chunk.text}")
    return "\n".join(blocks)


def build_messages(question: str, passages: list[ScoredChunk], mode: str) -> tuple[str, str]:
    improved = mode == "improved"
    system = IMPROVED_SYSTEM_PROMPT if improved else BASELINE_SYSTEM_PROMPT
    context = format_context(passages, improved=improved)
    if improved:
        user = f"Context:\n{context}\n\nQuestion: {question}"
    else:
        user = f"Context passages:\n{context}\n\nQuestion: {question}"
    return system, user


class RagPipeline:
    def __init__(
        self,
        embedder,
        reranker,
        llm: BaseLLM,
        baseline_index: SearchIndex,
        improved_index: SearchIndex,
        baseline_top_k: int = BASELINE_TOP_K,
        improved_top_k: int = IMPROVED_TOP_K,
        hybrid_candidates: int = HYBRID_CANDIDATES,
        rrf_k: int = RRF_K,
    ) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.llm = llm
        self.indexes = {"baseline": baseline_index, "improved": improved_index}
        self.baseline_top_k = baseline_top_k
        self.improved_top_k = improved_top_k
        self.hybrid_candidates = hybrid_candidates
        self.rrf_k = rrf_k

    @property
    def provider_info(self) -> LLMInfo:
        return self.llm.info

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, question: str, variant: str = "hybrid_structured", top_k: int | None = None) -> list[ScoredChunk]:
        if variant not in VARIANT_INFO:
            raise ValueError(f"Unknown retrieval variant: {variant}")
        top_k = top_k or VARIANT_INFO[variant]["top_k"]
        query_vec = self.embedder.encode_query(question)
        if variant == "dense_fixed":
            idx = self.indexes["baseline"]
            return [
                ScoredChunk(chunk=idx.chunks[i], rank=rank, dense_score=score, dense_rank=rank)
                for rank, (i, score) in enumerate(idx.search_dense(query_vec, top_k), start=1)
            ]
        if variant == "dense_structured":
            idx = self.indexes["improved"]
            return [
                ScoredChunk(chunk=idx.chunks[i], rank=rank, dense_score=score, dense_rank=rank)
                for rank, (i, score) in enumerate(idx.search_dense(query_vec, top_k), start=1)
            ]
        if variant == "hybrid_structured":
            idx = self.indexes["improved"]
            return idx.search_hybrid(
                query_vec, question, top_k=top_k, candidates=max(self.hybrid_candidates, top_k), rrf_k=self.rrf_k
            )
        if variant == "hybrid_rerank":
            if self.reranker is None:
                raise ValueError("The hybrid_rerank variant needs a reranker, but none was loaded.")
            idx = self.indexes["improved"]
            candidates = idx.search_hybrid(
                query_vec,
                question,
                top_k=max(self.hybrid_candidates, top_k),
                candidates=max(self.hybrid_candidates, top_k),
                rrf_k=self.rrf_k,
            )
            if not candidates:
                return []
            scores = self.reranker.score(question, [c.chunk.text for c in candidates])
            for candidate, score in zip(candidates, scores):
                candidate.rerank_score = float(score)
            candidates.sort(key=lambda c: (-(c.rerank_score or 0.0), -(c.rrf_score or 0.0)))
            top = candidates[:top_k]
            for rank, candidate in enumerate(top, start=1):
                candidate.rank = rank
            return top
        raise ValueError(f"Unknown retrieval variant: {variant}")

    # ------------------------------------------------------------------ answering
    def answer(self, question: str, mode: str = "improved", top_k: int | None = None) -> dict:
        question = re.sub(r"\s+", " ", (question or "")).strip()
        if not question:
            raise ValueError("Question must not be empty.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"Question is too long ({len(question)} characters; limit is {MAX_QUESTION_CHARS}).")
        if mode not in ("baseline", "improved"):
            raise ValueError("mode must be 'baseline' or 'improved'.")

        started = time.perf_counter()
        variant = "dense_fixed" if mode == "baseline" else "hybrid_structured"
        default_k = self.baseline_top_k if mode == "baseline" else self.improved_top_k
        passages = self.retrieve(question, variant=variant, top_k=top_k or default_k)
        retrieval_ms = (time.perf_counter() - started) * 1000.0
        if not passages:
            return self._refusal_response(
                question, mode, variant, [], "no_passages", retrieval_ms, 0.0,
                (time.perf_counter() - started) * 1000.0, "", guardrail={"checked": mode == "improved", "attribution": "none"},
            )

        system, user = build_messages(question, passages, mode)
        llm_started = time.perf_counter()
        raw = (self.llm.generate(system, user) or "").strip()
        llm_ms = (time.perf_counter() - llm_started) * 1000.0
        total_ms = (time.perf_counter() - started) * 1000.0

        if mode == "baseline":
            # Baseline = raw model behaviour: no citation check, no refusal guardrail.
            if detect_refusal(raw):
                return self._refusal_response(
                    question, mode, variant, passages, "llm_refusal", retrieval_ms, llm_ms, total_ms, raw,
                    answer_text=raw or REFUSAL_TEXT,
                    guardrail={"checked": False, "valid_citations": [], "dropped_citations": [], "attribution": "none"},
                )
            valid, _invalid = extract_citations(raw, max_n=len(passages))
            cited = self._cited_passages(passages, valid)
            return self._response(
                question, mode, variant, raw, False, None, None, cited, passages, retrieval_ms, llm_ms, total_ms, raw,
                guardrail={"checked": False, "valid_citations": valid, "dropped_citations": [], "attribution": "none"},
            )

        # ---- improved: refusal detection + citation guardrail (fail-closed) ----
        if not raw:
            return self._refusal_response(
                question, mode, variant, passages, "empty_answer", retrieval_ms, llm_ms, total_ms, raw,
                guardrail={"checked": True, "valid_citations": [], "dropped_citations": [], "attribution": "none"},
            )
        if detect_refusal(raw):
            return self._refusal_response(
                question, mode, variant, passages, "llm_refusal", retrieval_ms, llm_ms, total_ms, raw,
                guardrail={"checked": True, "valid_citations": [], "dropped_citations": [], "attribution": "model_refusal"},
            )

        cleaned, valid, dropped = sanitize_citations(raw, max_n=len(passages))
        if valid:
            if len(content_tokens(CITATION_RE.sub(" ", cleaned))) < MIN_CITED_ANSWER_TOKENS:
                return self._refusal_response(
                    question, mode, variant, passages, "no_content", retrieval_ms, llm_ms, total_ms, raw,
                    guardrail={
                        "checked": True,
                        "valid_citations": [],
                        "dropped_citations": dropped,
                        "attribution": "no_content",
                        "sentences": [],
                    },
                )
            cited = self._cited_passages(passages, valid)
            guardrail = {
                "checked": True,
                "valid_citations": valid,
                "dropped_citations": dropped,
                "attribution": "explicit",
                "sentences": [],
            }
            return self._response(
                question, mode, variant, cleaned, False, None, None, cited, passages, retrieval_ms, llm_ms, total_ms, raw,
                guardrail=guardrail,
            )

        # No usable labels: try the deterministic attribution fallback.
        verdict = attribute_answer(cleaned or raw, passages)
        if not verdict["supported"]:
            return self._refusal_response(
                question, mode, variant, passages, "unsupported_answer", retrieval_ms, llm_ms, total_ms, raw,
                guardrail={
                    "checked": True,
                    "valid_citations": [],
                    "dropped_citations": dropped,
                    "attribution": "attempted_failed",
                    "sentences": verdict["sentences"],
                },
            )
        ranks = verdict["ranks"]
        cited = self._cited_passages(passages, ranks)
        label_text = "".join(f"[S{rank}]" for rank in ranks)
        attributed = f"{cleaned or raw} Source: {label_text}"
        guardrail = {
            "checked": True,
            "valid_citations": ranks,
            "dropped_citations": dropped,
            "attribution": "auto",
            "sentences": verdict["sentences"],
        }
        return self._response(
            question, mode, variant, attributed, False, None, None, cited, passages, retrieval_ms, llm_ms, total_ms, raw,
            guardrail=guardrail,
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _cited_passages(passages: list[ScoredChunk], numbers: list[int]) -> list[tuple[int, ScoredChunk]]:
        by_rank = {p.rank: p for p in passages}
        return [(n, by_rank[n]) for n in numbers if n in by_rank]

    def _response(
        self,
        question: str,
        mode: str,
        variant: str,
        answer_text: str,
        refused: bool,
        refusal_reason: str | None,
        refusal_trigger: str | None,
        cited: list[tuple[int, ScoredChunk]],
        passages: list[ScoredChunk],
        retrieval_ms: float,
        llm_ms: float,
        total_ms: float,
        raw_answer: str,
        guardrail: dict | None = None,
    ) -> dict:
        number_for = {passage.chunk.chunk_id: number for number, passage in cited}
        sources = []
        for number, passage in cited:
            item = passage.to_dict()
            item["citation_number"] = number
            sources.append(item)
        retrieved = []
        for passage in passages:
            item = passage.to_dict()
            item["citation_number"] = number_for.get(passage.chunk.chunk_id)
            retrieved.append(item)
        info = self.provider_info
        return {
            "mode": mode,
            "variant": variant,
            "question": question,
            "answer": answer_text,
            "refused": refused,
            "refusal_trigger": refusal_trigger,
            "refusal_reason": refusal_reason,
            "citations": sources,
            "retrieved": retrieved,
            "raw_answer": raw_answer,
            "provider": {"provider": info.provider, "model": info.model, "label": info.label},
            "timings_ms": {
                "retrieval": round(retrieval_ms, 1),
                "llm": round(llm_ms, 1),
                "total": round(total_ms, 1),
            },
            "guardrail": guardrail or {"checked": mode == "improved", "valid_citations": [n for n, _ in cited], "dropped_citations": []},
            "top_k": len(passages),
        }

    def _refusal_response(
        self,
        question: str,
        mode: str,
        variant: str,
        passages: list[ScoredChunk],
        trigger: str,
        retrieval_ms: float,
        llm_ms: float,
        total_ms: float,
        raw_answer: str,
        guardrail: dict | None = None,
        answer_text: str | None = None,
    ) -> dict:
        reasons = {
            "llm_refusal": "The language model judged the retrieved passages insufficient; Sootra returned its canonical insufficiency message.",
            "unsupported_answer": "The draft answer cited no passage and could not be attributed to the retrieved passages with enough content-word overlap, so the fail-closed guardrail returned the canonical insufficiency message.",
            "empty_answer": "The language model returned an empty answer, so the guardrail returned the canonical insufficiency message.",
            "no_content": "The draft answer had no substantive content beyond citation labels, so the fail-closed guardrail returned the canonical insufficiency message.",
            "no_passages": "Retrieval returned no passages, so Sootra returned the canonical insufficiency message.",
        }
        refusal_text = REFUSAL_TEXT if mode == "improved" or not answer_text else answer_text
        return self._response(
            question,
            mode,
            variant,
            refusal_text,
            True,
            reasons.get(trigger, trigger),
            trigger,
            [],
            passages,
            retrieval_ms,
            llm_ms,
            total_ms,
            raw_answer,
            guardrail=guardrail,
        )
