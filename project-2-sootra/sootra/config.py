"""Central configuration for Sootra (paths, models, retrieval and prompt defaults)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_key_files() -> None:
    """Load KEY=VALUE pairs from .env (and a bare key from .groq_key) if present.

    Process environment variables win; these files are only a convenience so a
    reviewer can put GROQ_API_KEY in `.env` instead of exporting it in a shell.
    """
    for name in (".env", ".groq_key"):
        path = ROOT / name
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            continue
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
            else:
                key, value = "GROQ_API_KEY", line
            if key and value and key not in os.environ:
                os.environ[key] = value


_load_key_files()

DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
INDEX_DIR = DATA_DIR / "index"
REPORTS_DIR = ROOT / "reports"
WEB_DIR = ROOT / "web"
SCREENSHOT_DIR = ROOT / "docs" / "screenshots"

MANIFEST_PATH = CORPUS_DIR / "manifest.json"
INDEX_META_PATH = INDEX_DIR / "index_meta.json"
QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"
EVALUATION_PATH = REPORTS_DIR / "evaluation.json"

# --- Models ------------------------------------------------------------------
# Answer generation uses a hosted chat API (Groq's free tier by default); no
# local language model is loaded. Only the small MiniLM embedding model runs
# locally, because Groq has no embeddings endpoint and the FAISS indexes are
# built with it.
EMBED_MODEL = os.environ.get("SOOTRA_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.environ.get("SOOTRA_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
GROQ_MODEL = os.environ.get("SOOTRA_GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = os.environ.get("SOOTRA_GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_REASONING_EFFORT = os.environ.get("SOOTRA_GROQ_REASONING_EFFORT", "").strip().lower()
LLM_MAX_NEW_TOKENS = int(os.environ.get("SOOTRA_LLM_MAX_NEW_TOKENS", "140"))
GEMINI_MODEL = os.environ.get("SOOTRA_GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_MODEL = os.environ.get("SOOTRA_OPENAI_MODEL", "gpt-4o-mini")

# --- Chunking ----------------------------------------------------------------
FIXED_CHUNK_CHARS = 700
FIXED_CHUNK_OVERLAP = 100
STRUCTURED_TARGET_WORDS = 80
STRUCTURED_MAX_WORDS = 105
STRUCTURED_MIN_WORDS = 18

# --- Retrieval ---------------------------------------------------------------
# Baseline passages are about twice as long (~111 words), so it takes the top 4.
# Improved passages are ~50 words, so the same context budget is spent on 6 of them.
BASELINE_TOP_K = 4
IMPROVED_TOP_K = 6
DEFAULT_TOP_K = IMPROVED_TOP_K
HYBRID_CANDIDATES = 12
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

# Retrieval ablation reported in reports/evaluation.json
RETRIEVAL_VARIANTS = [
    "dense_fixed",
    "dense_structured",
    "hybrid_structured",
    "hybrid_rerank",
]

VARIANT_INFO = {
    "dense_fixed": {
        "label": "Dense · fixed chunks",
        "description": "Baseline: fixed 700-character windows, FAISS dense top-4.",
        "top_k": BASELINE_TOP_K,
        "chunks": "baseline",
    },
    "dense_structured": {
        "label": "Dense · section chunks",
        "description": "Section-aware chunks with heading metadata, FAISS dense top-6.",
        "top_k": IMPROVED_TOP_K,
        "chunks": "improved",
    },
    "hybrid_structured": {
        "label": "Hybrid RRF · section chunks",
        "description": "Section-aware chunks, dense top-12 + BM25 top-12 fused with RRF, top-6. Shipped as the improved mode.",
        "top_k": IMPROVED_TOP_K,
        "chunks": "improved",
    },
    "hybrid_rerank": {
        "label": "Hybrid RRF + cross-encoder rerank",
        "description": "Same hybrid candidates, re-scored by ms-marco-MiniLM-L-6-v2, top-6. Measured in the ablation but not shipped: it raised MRR and lowered full-fact recall.",
        "top_k": IMPROVED_TOP_K,
        "chunks": "improved",
    },
}

# --- Answering ---------------------------------------------------------------
REFUSAL_TEXT = "The available documents do not contain enough information to answer this question."
MAX_QUESTION_CHARS = 500

# Both prompts are short and example-driven. They were originally shaped on a
# small local model (which echoed long rule lists) and are kept concise for the
# hosted Groq model too: few rules, one worked example, an explicit refusal line.
BASELINE_SYSTEM_PROMPT = (
    "You are a helpful textile knowledge assistant. Use the numbered context passages to answer the question in under 90 words. "
    "Mention the passage number in square brackets, like [1], when you use a passage. "
    "If the context does not contain the answer, say that you do not know."
)

# Passages in improved mode are labelled [S1]..[S6] so labels cannot be confused
# with the numbers inside the text (temperatures, GSM ranges, percentages).
IMPROVED_SYSTEM_PROMPT = (
    "You are Sootra, a textile knowledge assistant. Answer the question using ONLY the context passages. "
    "Be concise, and keep numbers, units and names exactly as written. End every answer with the passage labels you used, "
    "like Source: [S2] or Source: [S2][S4]. If the context does not contain the answer, reply exactly: "
    f"\"{REFUSAL_TEXT}\"\n\n"
    "Example:\n"
    "Context:\n[S1] Care Guide — Wool: Hand wash wool at 30 °C and dry it flat.\n"
    "[S2] Care Guide — Cotton: Machine wash cotton at 40 °C.\n"
    "Question: How should wool be washed?\n"
    "Answer: Hand wash wool at 30 °C and dry it flat. Source: [S1]"
)
