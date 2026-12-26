"""Sootra web app: FastAPI backend for the RAG chat UI and its JSON API.

Run:
    py -m uvicorn app:app --host 127.0.0.1 --port 8010

Set GROQ_API_KEY before starting (free key at https://console.groq.com/keys).
Answers come from the Groq chat API; no local language model is loaded. Only the
small MiniLM embedder is loaded once at start-up. A lock serialises chat requests
so parallel browser tabs do not trip the free-tier rate limit.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sootra.config import (
    BASELINE_SYSTEM_PROMPT,
    BASELINE_TOP_K,
    EMBED_MODEL,
    EVALUATION_PATH,
    HYBRID_CANDIDATES,
    IMPROVED_SYSTEM_PROMPT,
    IMPROVED_TOP_K,
    INDEX_DIR,
    INDEX_META_PATH,
    LLM_MAX_NEW_TOKENS,
    MANIFEST_PATH,
    MAX_QUESTION_CHARS,
    QUESTIONS_PATH,
    REFUSAL_TEXT,
    REPORTS_DIR,
    ROOT,
    RRF_K,
    VARIANT_INFO,
    WEB_DIR,
)
from sootra.embeddings import Embedder
from sootra.index import SearchIndex
from sootra.llm import LLMError, build_llm
from sootra.rag import (
    ATTRIBUTION_MARGIN,
    ATTRIBUTION_MIN_COVERAGE,
    RagPipeline,
)

app = FastAPI(
    title="Sootra - Textile Knowledge Assistant",
    description="LabhTex AI/ML Engineer assignment, Project 2: a RAG chatbot over a nine-document textile handbook.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def _read_json(path: Path, fallback=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def _build_pipeline() -> RagPipeline:
    embedder = Embedder()
    baseline_index = SearchIndex.load("baseline")
    improved_index = SearchIndex.load("improved")
    llm = build_llm()
    # The cross-encoder reranker was measured in the retrieval ablation but is not
    # part of the shipped pipeline (see reports/evaluation.json and docs/IMPROVEMENT.md).
    return RagPipeline(embedder, reranker=None, llm=llm, baseline_index=baseline_index, improved_index=improved_index)


# The embedder is loaded once at import time. If no API key is configured the app
# still starts (the UI and Evaluation view work) and /api/chat explains what to set.
pipeline: RagPipeline | None = None
_pipeline_error: str | None = None
try:
    pipeline = _build_pipeline()
except LLMError as exc:
    _pipeline_error = str(exc)
_chat_lock = threading.Lock()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    mode: Literal["baseline", "improved"] = "improved"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    manifest = _read_json(MANIFEST_PATH, {}) or {}
    index_meta = _read_json(INDEX_META_PATH, {}) or {}
    info = pipeline.provider_info if pipeline is not None else None
    modes = index_meta.get("modes", {})
    llm_block = (
        {"provider": info.provider, "model": info.model, "label": info.label}
        if info is not None
        else {
            "provider": "unconfigured",
            "model": "",
            "label": "LLM key missing · set GROQ_API_KEY",
            "error": _pipeline_error,
        }
    )
    return {
        "status": "ok" if pipeline is not None else "degraded",
        "corpus": {
            "name": manifest.get("name", "Sootra Textile Knowledge Handbook (demo corpus)"),
            "documents": manifest.get("documents", 0),
            "pdf_documents": manifest.get("pdf_documents", 0),
            "txt_documents": manifest.get("txt_documents", 0),
            "source_chars": manifest.get("source_chars", 0),
        },
        "indexed": {
            "baseline": (modes.get("baseline") or {}).get("chunks", 0),
            "improved": (modes.get("improved") or {}).get("chunks", 0),
        },
        "embedding_model": EMBED_MODEL,
        "dim": ((modes.get("improved") or {}).get("dim")),
        "llm": llm_block,
        "modes": {
            "baseline": {
                "label": "Baseline",
                "variant": "dense_fixed",
                "retrieval": VARIANT_INFO["dense_fixed"]["label"],
                "top_k": BASELINE_TOP_K,
                "description": "Fixed 700-character chunks, dense top-4, plain prompt, raw answer. No citation check or refusal guardrail.",
                "prompt": BASELINE_SYSTEM_PROMPT,
            },
            "improved": {
                "label": "Improved",
                "variant": "hybrid_structured",
                "retrieval": VARIANT_INFO["hybrid_structured"]["label"],
                "top_k": IMPROVED_TOP_K,
                "description": "Section-aware passages, FAISS + BM25 fused with RRF (top-6), constrained prompt, citation check and fail-closed refusal.",
                "prompt": IMPROVED_SYSTEM_PROMPT,
            },
        },
        "retrieval": {
            "hybrid_candidates": HYBRID_CANDIDATES,
            "rrf_k": RRF_K,
            "max_new_tokens": LLM_MAX_NEW_TOKENS,
        },
        "guardrail": {
            "refusal_text": REFUSAL_TEXT,
            "attribution_min_coverage": ATTRIBUTION_MIN_COVERAGE,
            "attribution_margin": ATTRIBUTION_MARGIN,
        },
        "evaluation_available": EVALUATION_PATH.exists(),
    }


@app.get("/api/samples")
def samples() -> dict:
    data = _read_json(QUESTIONS_PATH, {}) or {}
    rows = []
    for item in data.get("questions", []):
        if not item.get("sample"):
            continue
        rows.append(
            {
                "id": item["id"],
                "tag": item.get("sample_tag", ""),
                "category": item.get("category", ""),
                "label": item.get("label", ""),
                "question": item["question"],
            }
        )
    return {"samples": rows}


@app.get("/api/documents")
def documents() -> dict:
    manifest = _read_json(MANIFEST_PATH, {}) or {}
    baseline_chunks = _read_json(INDEX_DIR / "baseline_chunks.json", []) or []
    improved_chunks = _read_json(INDEX_DIR / "improved_chunks.json", []) or []
    counts_base: dict[str, int] = {}
    counts_imp: dict[str, int] = {}
    sections: dict[str, set] = {}
    for chunk in baseline_chunks:
        counts_base[chunk["doc_id"]] = counts_base.get(chunk["doc_id"], 0) + 1
    for chunk in improved_chunks:
        counts_imp[chunk["doc_id"]] = counts_imp.get(chunk["doc_id"], 0) + 1
        sections.setdefault(chunk["doc_id"], set()).add(chunk.get("section_path") or chunk.get("section") or "")
    rows = []
    for doc in manifest.get("files", []):
        rows.append(
            {
                "id": doc["id"],
                "number": doc["number"],
                "filename": doc["filename"],
                "title": doc["title"],
                "subtitle": doc.get("subtitle", ""),
                "format": doc["format"],
                "bytes": doc.get("bytes"),
                "pages": doc.get("pages"),
                "source_chars": doc.get("source_chars"),
                "chunks_baseline": counts_base.get(doc["id"], 0),
                "chunks_improved": counts_imp.get(doc["id"], 0),
                "sections": len({s for s in sections.get(doc["id"], set()) if s}),
            }
        )
    return {
        "disclaimer": manifest.get("disclaimer", ""),
        "documents": rows,
    }


@app.get("/api/evaluation")
def evaluation() -> dict:
    report = _read_json(EVALUATION_PATH, None)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="No evaluation report yet. Run: py scripts/evaluate.py",
        )
    return report


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    question = " ".join(request.question.split())
    if not question:
        raise HTTPException(status_code=400, detail="Please type a question.")
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"No language-model provider is configured: {_pipeline_error}",
        )
    try:
        with _chat_lock:
            return pipeline.answer(question, mode=request.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"The language-model provider failed: {exc}",
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive API boundary
        raise HTTPException(status_code=500, detail=f"Could not answer the question: {exc}") from exc


@app.get("/api/evaluation/file", include_in_schema=False)
def evaluation_file() -> FileResponse:
    if not EVALUATION_PATH.exists():
        raise HTTPException(status_code=404, detail="No evaluation report yet.")
    return FileResponse(EVALUATION_PATH, media_type="application/json", filename="sootra_evaluation.json")


# Keep REPORT_DIR referenced so docs generators can import it from the app module.
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8010)
