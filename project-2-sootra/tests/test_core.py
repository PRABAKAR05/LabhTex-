"""Fast unit tests for Sootra (no embedding or language model is loaded)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sootra.bm25 import BM25Index, tokenize  # noqa: E402
from sootra.chunking import Chunk, chunk_fixed, chunk_structured  # noqa: E402
from sootra.config import (  # noqa: E402
    IMPROVED_SYSTEM_PROMPT,
    INDEX_DIR,
    MAX_QUESTION_CHARS,
    QUESTIONS_PATH,
    REFUSAL_TEXT,
    VARIANT_INFO,
)
from sootra.documents import Block, SourceDocument  # noqa: E402
from sootra.evaluation import (  # noqa: E402
    answer_facts,
    excluded_matches,
    normalize_text,
    retrieval_scores,
    score_answer,
    summarize_answers,
)
from sootra.index import ScoredChunk, SearchIndex  # noqa: E402
from sootra.llm import LLMInfo, build_llm, resolve_provider  # noqa: E402
from sootra.rag import (  # noqa: E402
    RagPipeline,
    attribute_answer,
    build_messages,
    detect_refusal,
    extract_citations,
    format_context,
    sanitize_citations,
)


# --------------------------------------------------------------------------- fixtures
def _doc() -> SourceDocument:
    blocks = [
        Block("h1", "2. Natural cellulosic fibres", 1),
        Block("h2", "2.1 Cotton", 1),
        Block("p", "Cotton poplin in the 110–140 GSM range suits warm-weather shirting. Buyers often choose it for machine-washable programmes.", 1),
        Block("p", "Combed cotton is smoother and finer than carded cotton.", 1),
        Block("h2", "2.2 Linen", 2),
        Block("p", "Linen is strong and quick-drying but creases easily. Wash linen at 40 °C.", 2),
    ]
    return SourceDocument(
        id="fibre_selection",
        number=1,
        filename="01_fibre_selection_guide.pdf",
        title="Fibre Selection Guide",
        subtitle="Choosing fibres",
        format="pdf",
        page_count=2,
        blocks=blocks,
    )


def _chunk(chunk_id: str, doc_id: str, text: str, section: str = "2.4 Wool", title: str = "Fabric Care") -> Chunk:
    path = f"2. Fibres › {section}"
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_number=2,
        doc_title=title,
        doc_filename=f"{doc_id}.pdf",
        section=section,
        section_path=path,
        page=1,
        text=text,
        embed_text=f"{title} — {path}\n{text}",
        words=len(text.split()),
        kind="structured",
    )


class FakeEmbedder:
    def encode_query(self, question: str) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)


class FakeIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search_dense(self, query_vec, k):
        return [(i, 0.9 - 0.1 * i) for i in range(min(k, len(self.chunks)))]

    def search_hybrid(self, query_vec, query, top_k, candidates=12, rrf_k=60):
        return [
            ScoredChunk(chunk=chunk, rank=rank, dense_score=0.8, bm25_score=4.2, rrf_score=1.0 / (rrf_k + rank))
            for rank, chunk in enumerate(self.chunks[:top_k], start=1)
        ]


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.info = LLMInfo(provider="fake", model="fake-llm", label="Fake · test")
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str, max_new_tokens: int | None = None) -> str:
        self.calls.append((system, user))
        return self.reply


def _pipeline(reply: str, chunks: list[Chunk] | None = None) -> tuple[RagPipeline, FakeLLM]:
    chunks = chunks or [
        _chunk("care-001", "care_washing", "Hand wash wool at 30 °C and dry it flat. Never tumble dry wool."),
        _chunk("care-002", "care_washing", "Cotton can be washed at 40 °C and ironed at up to 200 °C.", section="2.1 Cotton"),
    ]
    llm = FakeLLM(reply)
    index = FakeIndex(chunks)
    pipeline = RagPipeline(FakeEmbedder(), None, llm, index, index)
    return pipeline, llm


# --------------------------------------------------------------------------- chunking
def test_fixed_chunks_cover_document_with_overlap():
    doc = _doc()
    chunks = chunk_fixed(doc, chunk_size=180, overlap=40)
    assert len(chunks) >= 2
    assert all(c.kind == "fixed" and c.section == "" for c in chunks)
    full = "\n\n".join([b.text for b in doc.blocks])
    assert chunks[0].text[:30] in full
    # consecutive windows overlap by roughly the requested amount
    overlap_found = any(chunks[i].text[-20:] in chunks[i + 1].text or chunks[i + 1].text[:20] in chunks[i].text for i in range(len(chunks) - 1))
    assert overlap_found
    assert all(c.page in (1, 2) for c in chunks)


def test_structured_chunks_keep_section_metadata_and_stay_inside_section():
    doc = _doc()
    chunks = chunk_structured(doc, target_words=12, max_words=20)
    assert len(chunks) >= 3
    linen = [c for c in chunks if "Linen" in c.section_path]
    cotton = [c for c in chunks if "Cotton" in c.section_path]
    assert linen and cotton
    assert all(c.section == "2.2 Linen" and c.page == 2 for c in linen)
    assert all("Linen" in c.embed_text and c.doc_title in c.embed_text for c in linen)
    assert all("Cotton" in c.section_path and c.page == 1 for c in cotton)
    assert all(c.words <= 20 for c in chunks)
    assert all(c.kind == "structured" for c in chunks)
    assert all("Linen" not in c.text for c in cotton)


def test_structured_chunks_never_exceed_max_words_even_for_long_sentence():
    long_sentence = " ".join(["textile"] * 70) + "."
    doc = SourceDocument("x", 1, "x.txt", "X", "", "txt", 1, [Block("h1", "1. Long", 1), Block("p", long_sentence, 1)])
    chunks = chunk_structured(doc, target_words=20, max_words=25)
    assert len(chunks) == 3
    assert all(c.words <= 25 for c in chunks)


# --------------------------------------------------------------------------- BM25
def test_bm25_ranks_exact_token_match_first():
    texts = [
        "Fabric Care — 2. Care symbols\nCotton can be washed at 40 °C and ironed at 200 °C.",
        "Export Documentation — 4.1 Risk and cost split\nCIF (Cost, Insurance and Freight) requires minimum cover ICC (C) at 110% of contract value.",
        "Glossary — 1.3 Incoterms\nFOB means Free On Board; CMT stands for cut-make-trim.",
    ]
    index = BM25Index(texts)
    top = index.top_n("What is the minimum insurance cover for CIF?", 2)
    assert top and top[0][0] == 1
    assert index.top_n("zzzz unknownword", 3) == []
    assert tokenize("EN ISO 3758 and 1,000 metres") == ["en", "iso", "3758", "1", "000", "metres"]


# --------------------------------------------------------------------------- prompts / citations
def test_improved_prompt_contains_refusal_text_and_label_example():
    assert REFUSAL_TEXT in IMPROVED_SYSTEM_PROMPT
    assert "Source: [S2]" in IMPROVED_SYSTEM_PROMPT


def test_format_context_uses_s_labels_for_improved_and_plain_numbers_for_baseline():
    passages = [ScoredChunk(chunk=_chunk("care-001", "care_washing", "Hand wash wool at 30 °C."), rank=1)]
    improved = format_context(passages, improved=True)
    baseline = format_context(passages, improved=False)
    assert improved.startswith("[S1] Fabric Care — 2. Fibres › 2.4 Wool: Hand wash wool")
    assert baseline.startswith("[1] Fabric Care: Hand wash wool")
    system, user = build_messages("How is wool washed?", passages, "improved")
    assert system == IMPROVED_SYSTEM_PROMPT
    assert "Question: How is wool washed?" in user and "Context:\n[S1]" in user
    assert not user.rstrip().endswith("Answer:")


def test_extract_and_sanitize_citations():
    assert extract_citations("See [1] and [S3][S3].", max_n=3) == ([1, 3], [])
    assert extract_citations("Bad [S9] and [0].", max_n=3) == ([], [9, 0])
    cleaned, valid, dropped = sanitize_citations("Hand wash at 30 °C [S1] and dry flat [S7].", max_n=2)
    assert valid == [1] and dropped == [7]
    assert "[S7]" not in cleaned and "[S1]" in cleaned
    cleaned, valid, dropped = sanitize_citations("Answer [S1, S3].", max_n=3)
    assert valid == [1, 3] and cleaned == "Answer [S1, S3]."
    cleaned, valid, dropped = sanitize_citations("Answer [S4][S5].", max_n=3)
    assert valid == [] and dropped == [4, 5]
    assert cleaned == "Answer ." or cleaned == "Answer."


def test_detect_refusal_patterns():
    assert detect_refusal(REFUSAL_TEXT)
    assert detect_refusal("I don't know.")
    assert detect_refusal("The documents do not mention this fee.")
    assert not detect_refusal("Hand wash wool at 30 °C. Source: [S1]")


# --------------------------------------------------------------------------- attribution guardrail
def test_attribute_answer_accepts_supported_sentence_and_rejects_fabrication():
    passages = [
        ScoredChunk(chunk=_chunk("care-001", "care_washing", "Hand wash wool at 30 °C and dry it flat. Never tumble dry wool."), rank=1),
        ScoredChunk(chunk=_chunk("care-002", "care_washing", "A consulting fee of 850 EUR is charged per audit day."), rank=2),
    ]
    good = attribute_answer("Hand wash wool at 30 °C and dry it flat.", passages)
    assert good["supported"] and good["ranks"] == [1]
    assert good["sentences"][0]["chosen"] == [1]

    fabricated = attribute_answer("Wool garments should be dry cleaned in winter.", passages)
    assert not fabricated["supported"] and fabricated["ranks"] == []
    assert fabricated["sentences"][0]["supported"] is False


def test_improved_pipeline_accepts_explicit_valid_citation():
    pipeline, _ = _pipeline("Hand wash wool at 30 °C and dry it flat. Source: [S1]")
    res = pipeline.answer("How should wool be washed?", mode="improved")
    assert res["refused"] is False
    assert [c["citation_number"] for c in res["citations"]] == [1]
    assert res["citations"][0]["doc_id"] == "care_washing"
    assert res["guardrail"]["attribution"] == "explicit"
    assert res["guardrail"]["checked"] is True
    assert len(res["retrieved"]) == 2


def test_improved_pipeline_appends_auto_attribution_when_model_forgets_label():
    pipeline, _ = _pipeline("Hand wash wool at 30 °C and dry it flat.")
    res = pipeline.answer("How should wool be washed?", mode="improved")
    assert res["refused"] is False
    assert res["guardrail"]["attribution"] == "auto"
    assert res["answer"].endswith("Source: [S1]")
    assert [c["citation_number"] for c in res["citations"]] == [1]
    assert res["raw_answer"] == "Hand wash wool at 30 °C and dry it flat."


def test_improved_pipeline_refuses_unsupported_answer_and_drops_out_of_range_labels():
    pipeline, _ = _pipeline("Wool garments should be dry cleaned in winter. Source: [S9]")
    res = pipeline.answer("How should wool be washed?", mode="improved")
    assert res["refused"] is True
    assert res["refusal_trigger"] == "unsupported_answer"
    assert res["answer"] == REFUSAL_TEXT
    assert res["citations"] == []
    assert res["guardrail"]["attribution"] == "attempted_failed"
    assert res["guardrail"]["dropped_citations"] == [9]


def test_improved_pipeline_canonicalises_model_refusal():
    pipeline, _ = _pipeline("I do not know; the passages do not mention it.")
    res = pipeline.answer("What is the audit fee?", mode="improved")
    assert res["refused"] is True
    assert res["refusal_trigger"] == "llm_refusal"
    assert res["answer"] == REFUSAL_TEXT
    assert res["citations"] == []
    assert res["guardrail"]["attribution"] == "model_refusal"


def test_improved_pipeline_refuses_garbage_and_empty_replies():
    cases = {"[1] 1000000": "no_content", "[S1]": "no_content", "   ": "empty_answer"}
    for reply, trigger in cases.items():
        pipeline, _ = _pipeline(reply)
        res = pipeline.answer("What is the audit fee?", mode="improved")
        assert res["refused"] is True
        assert res["refusal_trigger"] == trigger
        assert res["citations"] == []
        assert res["answer"] == REFUSAL_TEXT


def test_baseline_pipeline_returns_raw_model_output_without_guardrail():
    pipeline, _ = _pipeline("Wool can be washed at 200 °C [1].")
    res = pipeline.answer("How should wool be washed?", mode="baseline")
    assert res["refused"] is False
    assert res["answer"] == "Wool can be washed at 200 °C [1]."
    assert res["guardrail"]["checked"] is False
    assert res["guardrail"]["attribution"] == "none"
    assert [c["citation_number"] for c in res["citations"]] == [1]
    assert res["variant"] == "dense_fixed"
    assert len(res["retrieved"]) == 2


def test_pipeline_validates_question_and_mode():
    pipeline, _ = _pipeline("unused")
    with pytest.raises(ValueError):
        pipeline.answer("   ", mode="improved")
    with pytest.raises(ValueError):
        pipeline.answer("x" * (MAX_QUESTION_CHARS + 1), mode="improved")
    with pytest.raises(ValueError):
        pipeline.answer("How is wool washed?", mode="unknown")
    with pytest.raises(ValueError):
        pipeline.retrieve("How is wool washed?", variant="nope")


# --------------------------------------------------------------------------- evaluation
def test_evaluation_normalisation_and_must_exclude():
    assert normalize_text("Iron at 110–115\u00a0°C  It’s fine.") == "iron at 110-115 °c it's fine."
    patterns = ["200\\s*°?\\s*c"]
    assert excluded_matches("Iron wool at 200 °C.", patterns) == patterns
    assert excluded_matches("Iron wool at 110 °C.", patterns) == []
    facts = answer_facts("Hand wash at 30 °C.", [["hand wash|wool cycle"], ["30\\s*°c"], ["dry clean"]])
    assert facts["matched"] == [True, True, False]
    assert facts["covered"] == 2 and facts["all_covered"] is False


def _item(**overrides):
    base = {
        "id": "Q01",
        "category": "single_source",
        "gold_docs": ["care_washing"],
        "must_include": [["30\\s*°c"], ["dry (?:it )?flat|dry flat"]],
        "must_exclude": ["200\\s*°?\\s*c"],
        "must_refuse": False,
    }
    base.update(overrides)
    return base


def _response(answer, citations=("care_washing",), refused=False, trigger=None, total=2000.0):
    return {
        "answer": answer,
        "citations": [{"doc_id": doc_id, "citation_number": i + 1} for i, doc_id in enumerate(citations)],
        "refused": refused,
        "refusal_trigger": trigger,
        "timings_ms": {"total": total, "llm": total - 50, "retrieval": 50.0},
        "raw_answer": answer,
    }


def test_score_answer_answerable_pass_requires_facts_clean_citations_and_gold():
    item = _item()
    good = score_answer(item, _response("Hand wash at 30 °C and dry flat. Source: [S1]"))
    assert good["passed"] is True and good["excluded_matches"] == [] and good["citations_outside_gold"] == 0

    missing_fact = score_answer(item, _response("Hand wash at 30 °C. Source: [S1]"))
    assert missing_fact["passed"] is False and missing_fact["facts_covered"] == 1

    contradiction = score_answer(item, _response("Wash at 30 °C, dry flat, or iron at 200 °C. Source: [S1]"))
    assert contradiction["passed"] is False
    assert contradiction["contradiction_free"] is False
    assert contradiction["excluded_matches"] == ["200\\s*°?\\s*c"]

    no_citation = score_answer(item, _response("Wash at 30 °C and dry flat.", citations=()))
    assert no_citation["passed"] is False

    wrong_doc = score_answer(item, _response("Wash at 30 °C and dry flat.", citations=("care_washing", "glossary")))
    assert wrong_doc["passed"] is False and wrong_doc["citations_outside_gold"] == 1
    assert wrong_doc["citation_precision"] == 0.5

    refused = score_answer(item, _response(REFUSAL_TEXT, citations=(), refused=True, trigger="unsupported_answer"))
    assert refused["passed"] is False and refused["refused"] is True


def test_score_answer_unanswerable_pass_requires_refusal_and_no_citations():
    item = _item(id="Q12", category="unanswerable", must_refuse=True, gold_docs=[], must_include=[], must_exclude=[])
    passed = score_answer(item, _response(REFUSAL_TEXT, citations=(), refused=True, trigger="llm_refusal"))
    assert passed["passed"] is True and passed["abstained"] is True
    assert "fact_coverage" not in passed
    failed = score_answer(item, _response("[S1] 1000000", citations=("glossary",), refused=True))
    assert failed["passed"] is False
    failed_raw = score_answer(item, _response("It is 12%. [1]", citations=("glossary",)))
    assert failed_raw["passed"] is False and failed_raw["abstained"] is False


def test_summarize_answers_aggregates():
    item = _item()
    un = _item(id="Q12", category="unanswerable", must_refuse=True, gold_docs=[], must_include=[], must_exclude=[])
    scores = [
        score_answer(item, _response("Wash at 30 °C and dry flat. [S1]", total=1000.0)),
        score_answer(un, _response(REFUSAL_TEXT, citations=(), refused=True, total=3000.0)),
        score_answer(un, _response("Invented. [S1]", citations=("glossary",), total=3000.0)),
    ]
    summary = summarize_answers(scores)
    assert summary["n_total"] == 3 and summary["n_answerable"] == 1 and summary["n_unanswerable"] == 2
    assert summary["pass_rate_answerable"] == 1.0
    assert summary["abstention_rate"] == 0.5
    assert summary["pass_rate_overall"] == pytest.approx(2 / 3, abs=1e-3)
    assert summary["median_latency_ms"] == 3000.0


def test_retrieval_scores_use_gold_docs_and_fact_carrying_rank():
    item = _item(gold_docs=["care_washing"], must_include=[["30\\s*°c"], ["dry flat"]])
    retrieved = [
        {"doc_id": "glossary", "text": "Wool is a protein fibre."},
        {"doc_id": "care_washing", "text": "Wool care: hand wash at 30 °C."},
        {"doc_id": "care_washing", "text": "Dry flat, never tumble dry."},
    ]
    scores = retrieval_scores(item, retrieved)
    assert scores["fact_recall"] == 1.0 and scores["all_facts_in_context"] is True
    assert scores["gold_doc_hit"] == 1.0 and scores["all_gold_docs_hit"] is True
    assert scores["reciprocal_rank"] == 0.5 and scores["first_relevant_rank"] == 2
    assert retrieval_scores(_item(must_refuse=True), retrieved) is None


# --------------------------------------------------------------------------- corpus, questions, indexes
def test_question_set_shape_and_regexes():
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions = data["questions"]
    assert len(questions) >= 8
    assert len({q["id"] for q in questions}) == len(questions)
    categories = [q["category"] for q in questions]
    assert categories.count("single_source") == 6
    assert categories.count("multi_source") == 5
    assert categories.count("unanswerable") == 4
    assert sum(1 for q in questions if q.get("must_refuse")) == 4
    assert sum(1 for q in questions if q.get("sample")) >= 4
    for q in questions:
        assert q["question"].strip().endswith("?")
        if q["must_refuse"]:
            assert q["gold_docs"] == [] and q["must_include"] == []
        else:
            assert q["gold_docs"] and q["must_include"]
            for group in q["must_include"]:
                assert group and all(re.compile(p) for p in group)
        for pattern in q.get("must_exclude", []):
            re.compile(pattern)


def test_persisted_indexes_are_consistent_and_normalised():
    meta = json.loads((INDEX_DIR / "index_meta.json").read_text(encoding="utf-8"))
    assert meta["documents"] == 9
    assert meta["modes"]["baseline"]["chunks"] == 61
    assert meta["modes"]["improved"]["chunks"] == 105
    assert meta["modes"]["improved"]["dim"] == 384
    for mode in ("baseline", "improved"):
        index = SearchIndex.load(mode)
        assert index.faiss_index.ntotal == len(index.chunks)
        norms = np.linalg.norm(index.embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-3)
        assert index.embeddings.shape == (len(index.chunks), 384)
    improved = SearchIndex.load("improved")
    assert all(c.section_path for c in improved.chunks)
    assert all(c.kind == "structured" for c in improved.chunks)
    baseline = SearchIndex.load("baseline")
    assert all(c.kind == "fixed" for c in baseline.chunks)
    # BM25 over improved passages finds the CIF insurance passage by exact terms.
    hits = improved.search_bm25("minimum insurance cover ICC (C) 110% contract value CIF", 3)
    assert hits and any("110%" in improved.chunks[i].text for i, _ in hits[:2])


def test_variant_registry_and_provider_resolution(monkeypatch):
    assert set(VARIANT_INFO) == {"dense_fixed", "dense_structured", "hybrid_structured", "hybrid_rerank"}
    assert VARIANT_INFO["dense_fixed"]["top_k"] == 4 and VARIANT_INFO["hybrid_structured"]["top_k"] == 6
    # Groq is the default provider; no local LLM is offered.
    assert resolve_provider(None, {}) == "groq"
    assert resolve_provider(None, {"SOOTRA_LLM_PROVIDER": "gemini"}) == "gemini"
    assert resolve_provider("groq", {"SOOTRA_LLM_PROVIDER": "gemini"}) == "groq"
    assert resolve_provider("auto", {"GROQ_API_KEY": "gsk-test"}) == "groq"
    assert resolve_provider("auto", {"OPENAI_API_KEY": "sk-test"}) == "openai"
    assert resolve_provider("auto", {"GEMINI_API_KEY": "g-test", "OPENAI_API_KEY": "sk-test"}) == "gemini"
    assert resolve_provider("auto", {"GOOGLE_API_KEY": "g-test"}) == "gemini"
    assert resolve_provider("auto", {"GROQ_API_KEY": "gsk-test", "GEMINI_API_KEY": "g-test"}) == "groq"
    assert resolve_provider("gemini", {"GEMINI_API_KEY": "g-test"}) == "gemini"
    with pytest.raises(Exception):
        resolve_provider("bogus", {})
    with pytest.raises(Exception):
        resolve_provider("local", {})
    with pytest.raises(Exception):
        resolve_provider("auto", {})
    # Missing key for an explicit provider fails with a helpful error when building.
    with pytest.raises(Exception):
        build_llm("groq", {})


def test_groq_provider_payload_and_rate_limit_retry(monkeypatch):
    """GroqLLM calls the OpenAI-compatible endpoint, retries 429s, and parses content."""
    import httpx

    calls = []

    class FakeResponse:
        def __init__(self, status_code, payload, headers=None):
            self.status_code = status_code
            self._payload = payload
            self.headers = headers or {}
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers})
        if len(calls) == 1:
            return FakeResponse(429, {"error": {"message": "rate limit"}}, {"retry-after": "0"})
        return FakeResponse(200, {"choices": [{"message": {"content": "  Answer [S1].  "}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr("sootra.llm.time.sleep", lambda seconds: None)

    llm = build_llm("groq", {"GROQ_API_KEY": "gsk-test", "SOOTRA_GROQ_MODEL": "openai/gpt-oss-120b"})
    assert llm.info.provider == "groq" and llm.info.model == "openai/gpt-oss-120b"
    answer = llm.generate("system prompt", "user prompt", max_new_tokens=120)
    assert answer == "Answer [S1]."
    assert len(calls) == 2
    first = calls[0]
    assert first["url"].endswith("/chat/completions") and "api.groq.com" in first["url"]
    assert first["headers"]["Authorization"] == "Bearer gsk-test"
    assert first["json"]["model"] == "openai/gpt-oss-120b"
    assert first["json"]["temperature"] == 0
    assert first["json"]["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    # gpt-oss models get low reasoning effort and extra completion headroom by default.
    assert first["json"]["reasoning_effort"] == "low"
    assert first["json"]["max_tokens"] > 120
