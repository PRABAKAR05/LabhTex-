# Sootra — AI Chatbot Using RAG for Textile Knowledge

**LabhTex AI/ML Engineer assignment · Project 2**

Sootra (*sootra* — thread) is a retrieval-augmented textile knowledge assistant. It answers questions from a small handbook of textile documents, shows the exact document, section and page each answer comes from, and says **“The available documents do not contain enough information to answer this question.”** when the documents do not cover the question.

It ships with a working web app (Chat, Evaluation and Method views), a **hosted Groq LLM** for answer generation (free API, **no local generative model** — the only model loaded locally is the small MiniLM embedder), two answering modes (**Improved** and **Baseline**) for an honest before/after comparison, a 15-question evaluation report, 25 automated tests, live API/UI checks and 16 documentation screenshots.

![Sootra chat — cited answer with sources](docs/screenshots/02-chat-answer-source.png)

---

## Contents

1. [What is implemented](#1-what-is-implemented)
2. [Tech stack](#2-tech-stack)
3. [Quick start](#3-quick-start)
4. [Configuration](#4-configuration)
5. [Using the app](#5-using-the-app)
6. [HTTP API](#6-http-api)
7. [Command-line tools](#7-command-line-tools)
8. [Rebuilding from scratch](#8-rebuilding-from-scratch)
9. [Knowledge base](#9-knowledge-base)
10. [Evaluation summary](#10-evaluation-summary)
11. [Tests and UI checks](#11-tests-and-ui-checks)
12. [Screenshots](#12-screenshots)
13. [Project structure](#13-project-structure)
14. [Architecture](#14-architecture)
15. [Limitations and assumptions](#15-limitations-and-assumptions)
16. [Credits and licences](#16-credits-and-licences)

---

## 1. What is implemented

| Brief requirement | Where it is delivered |
|---|---|
| Read a PDF/TXT knowledge base | `sootra/documents.py` (pypdf for PDF + text extraction), 9 documents: 7 PDF, 2 TXT (`data/corpus/`) |
| Extract text and split into chunks | `sootra/chunking.py`: baseline fixed 700-char windows (61 chunks) and improved heading-aware passages (105 passages) |
| Generate embeddings and store in a vector DB | `sootra/embeddings.py` (`sentence-transformers/all-MiniLM-L6-v2`, 384-d, mean pooling, L2-normalised, runs locally on CPU) and `sootra/index.py` (FAISS `IndexFlatIP` exact cosine; `data/index/`) |
| Retrieve and pass context to an LLM | `sootra/rag.py` — improved: dense top-12 + BM25 top-12 → Reciprocal Rank Fusion → top-6; generation by the **Groq Chat Completions API** (`openai/gpt-oss-120b` by default, temperature 0) with optional Gemini / OpenAI by config |
| Simple chat UI showing source names and references | `web/` single-page app (`web/index.html`, `web/styles.css`, `web/app.js`); every answer shows citation chips `[S#]`, document-name source cards, section path, page and excerpt; clicking a chip jumps to the source |
| Explicit “information insufficient” message | Canonical refusal in `sootra/config.py` (`REFUSAL_TEXT`); enforced by the fail-closed guardrail in `sootra/rag.py` and rendered as a dedicated panel in the UI |
| Test with ≥ 8 questions (answerable, multi-section, unavailable) | 15 questions in `evaluation/questions.json`: 6 single-source, 5 multi-source/multi-section, 4 unanswerable |
| ≥ 2 improvement suggestions, ≥ 1 implemented, before/after on the same questions | 4 shipped improvements + 1 measured-and-rejected + suggestions; full write-up in [`docs/IMPROVEMENT.md`](docs/IMPROVEMENT.md); report in `reports/evaluation.json`; Evaluation view in the app |
| Architecture diagram / flowchart | Mermaid diagrams in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); interactive flow and “what the data shows” cards in the app's Method view |
| README with setup and environment configuration | This file + `.env.example` |
| Instructions to run the working demo | [Quick start](#3-quick-start), [Using the app](#5-using-the-app) |
| 3–5 conversation screenshots | 16 screenshots in `docs/screenshots/` (welcome, cited answer, citation jump, retrieval details, baseline mode, refusal, evaluation, method, mobile) |
| Test results and an improvement note | [Tests and UI checks](#11-tests-and-ui-checks), [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md), [`docs/IMPROVEMENT.md`](docs/IMPROVEMENT.md) |
| Limitations and assumptions | [Section 15](#15-limitations-and-assumptions) and `docs/IMPROVEMENT.md` §5 |

**Headline result:** on the same 15 questions, with the same Groq model, the improved pipeline passes **14/15 (93.3%)** and refuses **4/4** unanswerable questions with zero citations, up from the baseline's **6/15 (40.0%)**. See [§10](#10-evaluation-summary).

---

## 2. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Backend | Python 3.11+ (developed on 3.13.2), FastAPI + Uvicorn, Pydantic | Small, typed API; single process loads the embedder and indexes once |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` run through `transformers` (PyTorch) | 384-d, CPU-friendly, no `sentence-transformers` package needed. Groq has no embeddings endpoint, and the FAISS indexes are built with MiniLM, so the encoder stays local — it is an embedding model, not a generative LLM |
| Lexical retrieval | In-house BM25 (`sootra/bm25.py`, k1 = 1.5, b = 0.75) | Few documents, no extra dependency, fully auditable |
| Vector store | FAISS `IndexFlatIP` over L2-normalised vectors (exact cosine) | Exact search is trivially fast at this corpus size and fully reproducible |
| Fusion | Reciprocal Rank Fusion, k = 60 | Rank-based, no score calibration between BM25 and cosine |
| Generation | **Groq Chat Completions API** (OpenAI-compatible REST): `openai/gpt-oss-120b` by default, `temperature=0`, `reasoning_effort=low`, 140-token answer budget + 600 tokens of hidden-reasoning headroom; optional Google Gemini or OpenAI via `SOOTRA_LLM_PROVIDER` | Free tier with no card and no local generative model to download or run; answers arrive in ~1–2 s and follow the citation prompt reliably. `httpx` client retries 429/5xx/network errors with backoff |
| Frontend | Vanilla HTML/CSS/JS single-page app, bundled Fraunces + Manrope fonts, no build step | Nothing to compile; served by FastAPI |
| Evaluation | `scripts/evaluate.py` → `reports/evaluation.json`; `scripts/rescore.py` for deterministic re-scoring | Machine-readable evidence rendered by the Evaluation view |
| Tests | `pytest` (25 unit/integration tests), `httpx` API smoke script, Playwright UI checks | See [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md) |

---

## 3. Quick start

**Prerequisites**

- Python 3.11 or newer (`py` launcher on Windows; `python3` elsewhere). Tested on Windows 11 with Python 3.13.2 and CPU only.
- **A free Groq API key** from <https://console.groq.com/keys> — required for chat. No credit card is needed for the free tier.
- Internet access for Groq API calls (and **once** for Hugging Face if `all-MiniLM-L6-v2`, ≈ 90 MB, is not already cached). No generative model weights are downloaded.
- About 1 GB of free disk space (PyTorch CPU, MiniLM cache, index files) and 8 GB+ RAM recommended.
- Chrome is needed only for `scripts/capture_screenshots.py`, not for the app.

**Run the demo** (from the project root `LabhTex-Project2`):

```powershell
py -m pip install -r requirements.txt

# optional but recommended: an isolated environment
py -m venv .venv
.venv\Scripts\Activate.ps1        # bash: source .venv/bin/activate

# give Sootra your Groq key — choose one of:
#   1) copy .env.example to .env and set  GROQ_API_KEY=gsk_...
#   2) save just the key in a file named .groq_key in this folder
#   3) PowerShell:  $env:GROQ_API_KEY = "gsk_..."

py -m uvicorn app:app --host 127.0.0.1 --port 8010
```

Open **http://127.0.0.1:8010** in a browser. Interactive API docs are at http://127.0.0.1:8010/docs.

- First start takes ~5–15 s while the MiniLM embedder and both FAISS indexes load; `/api/health` returns when ready.
- A typical improved answer arrives in **~1–2 seconds** (retrieval ≈ 30 ms + Groq API call). Questions are answered one at a time (a lock serialises chat requests so parallel tabs do not trip the free-tier rate limit).
- **Without a key the server still starts:** the header shows a “key missing” state (`/api/health` → `status: "degraded"`), the Evaluation and Method views work, and `POST /api/chat` returns HTTP **503** with a readable message telling you to set `GROQ_API_KEY`. See [§4](#4-configuration).
- The knowledge base and both indexes are already built and committed under `data/`, and `reports/evaluation.json` already holds the full evaluation — **no rebuild or evaluation run is required to run the demo**.

```bash
# macOS / Linux equivalents
python3 -m pip install -r requirements.txt
export GROQ_API_KEY=gsk_...        # or put it in .env / .groq_key
python3 -m uvicorn app:app --host 127.0.0.1 --port 8010
```

---

## 4. Configuration

Sootra reads configuration from **process environment variables**. As a convenience it also auto-loads `KEY=VALUE` pairs from `.env` in the project root and a bare key from `.groq_key` at import time; real environment variables take precedence. Both files are listed in `.gitignore` — never commit a key. `.env.example` is a documented template.

| Variable | Default | Purpose |
|---|---|---|
| `SOOTRA_LLM_PROVIDER` | `groq` | `groq` \| `gemini` \| `openai` \| `auto`. `auto` picks the first provider with a key, in the order **Groq → Gemini → OpenAI** |
| `GROQ_API_KEY` | unset | Free key from <https://console.groq.com/keys> (required for the Groq provider) |
| `SOOTRA_GROQ_MODEL` | `openai/gpt-oss-120b` | Any chat model available to your Groq account (e.g. `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) |
| `SOOTRA_GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Override for an OpenAI-compatible Groq endpoint/proxy |
| `SOOTRA_GROQ_REASONING_EFFORT` | `low` for `openai/gpt-oss*`, else unset | `low` \| `medium` \| `high`; when set, the request also gets +600 completion tokens of reasoning headroom |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | unset | Key for the Gemini REST provider |
| `OPENAI_API_KEY` | unset | Key for the OpenAI Chat Completions provider |
| `SOOTRA_GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `SOOTRA_OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `SOOTRA_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model (changing it requires rebuilding the indexes) |
| `SOOTRA_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used only by the `hybrid_rerank` ablation variant (`scripts/evaluate.py`) |
| `SOOTRA_LLM_MAX_NEW_TOKENS` | `140` | Answer token budget; for gpt-oss models the client adds 600 tokens of hidden-reasoning headroom at request time |
| `SOOTRA_LOG_RATE_LIMIT` | unset | Set to `1` to log Groq's remaining requests/tokens (from response headers) to stderr |

Model constants and prompts live in `sootra/config.py` (`BASELINE_SYSTEM_PROMPT`, `IMPROVED_SYSTEM_PROMPT`, `REFUSAL_TEXT`, `BASELINE_TOP_K=4`, `IMPROVED_TOP_K=6`, `HYBRID_CANDIDATES=12`, `RRF_K=60`, `MAX_QUESTION_CHARS=500`).

**Examples**

```powershell
# PowerShell — Groq via a process environment variable
$env:GROQ_API_KEY = "gsk_..."; py -m uvicorn app:app --host 127.0.0.1 --port 8010

# PowerShell — use Gemini instead of Groq
$env:SOOTRA_LLM_PROVIDER = "gemini"; $env:GEMINI_API_KEY = "…"; py -m uvicorn app:app --host 127.0.0.1 --port 8010

# PowerShell — pin a different Groq model
$env:SOOTRA_GROQ_MODEL = "openai/gpt-oss-20b"; py -m uvicorn app:app --host 127.0.0.1 --port 8010
```

```bash
# bash
export SOOTRA_LLM_PROVIDER=openai OPENAI_API_KEY=…
python -m uvicorn app:app --host 127.0.0.1 --port 8010
```

- The provider actually in use is shown in the header status pill, in every chat response (`provider`), and in `reports/evaluation.json` when you run an evaluation.
- The submitted `reports/evaluation.json` and screenshots were produced with the **Groq** provider (`openai/gpt-oss-120b`, free tier). The Gemini and OpenAI REST clients share the same tested request helper, but they were not evaluated live here because no Gemini/OpenAI key was used.
- CLI scripts accept `--provider groq|gemini|openai|auto` for a single run. An old value of `local` is rejected with a clear error: there is no local generative LLM in this version.
- **Provider resolution order:** explicit `--provider` argument → `SOOTRA_LLM_PROVIDER` environment variable → `groq`.
- **Groq free-tier limits observed during this work (this account/key):** 100 requests per day and 8,000 tokens per minute **per model**. A full evaluation uses 30 requests and is paced 9 s apart (see [§7](#7-command-line-tools)); the API retry helper honours `Retry-After` and backs off on 429/5xx/network errors (up to 6 attempts, waits capped at 60 s) and logs each retry to stderr.

---

## 5. Using the app

The single-page app has three views, switched from the header (**Chat**, **Evaluation**, **Method**).

**Chat**

1. Pick a mode with the **Improved / Baseline** switch (default: Improved). Improved = section-aware chunks, hybrid dense+BM25 retrieval with RRF, the constrained Sootra prompt, and the fail-closed citation guardrail. Baseline = fixed 700-char chunks, dense top-4, a generic prompt and the raw model answer with no guardrail — kept so the comparison can be reproduced live from the UI.
2. Type a question (≤ 500 characters) or click a sample chip. The six chips are grouped by what the handbook can do with them: **single source** (Q01, Q05), **multi-source** (Q07, Q08, Q10) and **not in the documents — should be refused** (Q12). How each of them scores is shown in the Evaluation view.
3. Each improved answer card shows:
   - **the answer**, ending with a validated `Source: [S#]` line (or the canonical insufficiency panel when refused);
   - **citation chips** that scroll to and flash the matching source card;
   - an **attribution note** when the model gave no usable labels and the deterministic fallback matched sentences to passages, or when a draft was adjusted/refused by the guardrail (in the Groq evaluation every answered improved response came back with explicit labels, so no note was needed);
   - **source cards** with document name, section path, page and the exact retrieved excerpt;
   - a collapsible **Retrieval & guardrail details** panel: every retrieved passage with dense, BM25 and RRF scores and whether it was cited, the guardrail's sentence-by-sentence attribution table, and the raw model draft.
   - Baseline answers show the raw text, a “guardrail off” badge, draft vs displayed text when they differ, and any extracted `[n]` citations. With the Groq model the baseline often writes full-width `【n】` citations or reference artifacts — the UI shows the raw text and does not count those as citations, which is exactly the baseline's traceability gap.
4. **New chat** resets the conversation. The conversation is single-turn (each question is answered independently).

**Evaluation** renders `reports/evaluation.json` live: headline before/after KPIs, the retrieval ablation table over four variants, the metric definitions, and all 15 questions with baseline and improved answers side by side, fact-group matches, contradiction checks and citations. When the report carries a post-run `rescoring` block, the view shows a “Scoring re-scored after run” chip and explains it in the completion banner. The same data is at `GET /api/evaluation`.

**Method** explains the pipeline (ingest → chunk → embed + BM25 → retrieve/RRF → prompt → Groq → guardrail → answer), what each improvement does, the honest evidence from the report, the guardrail rules and the failure modes that are known. The evidence numbers are hydrated from the report at runtime.

---

## 6. HTTP API

| Method | Path | Description |
|---|---|---|
| GET | `/` | Serves the single-page app |
| GET | `/api/health` | Status (`ok` or `degraded` if the LLM key is missing), corpus counts, indexed chunks per mode, embedding model/dim, active LLM provider, mode descriptions |
| GET | `/api/samples` | The six sample questions (id, question, label, category, flags) |
| GET | `/api/documents` | The nine corpus documents with chunk counts, page counts and the demo-corpus disclaimer |
| GET | `/api/evaluation` | The full evaluation report (`reports/evaluation.json`) |
| GET | `/api/evaluation/file` | Same report as a downloadable JSON file |
| POST | `/api/chat` | Ask a question: `{"question": "...", "mode": "improved" \| "baseline"}` |
| GET | `/docs` | FastAPI's interactive OpenAPI documentation |

**Example**

```powershell
$body = @{ question = "What insurance cover does CIF require?"; mode = "improved" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8010/api/chat -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

```bash
curl -s -X POST http://127.0.0.1:8010/api/chat -H "Content-Type: application/json" \
  -d '{"question":"What insurance cover does CIF require?","mode":"improved"}'
```

`POST /api/chat` returns the final `answer`, `refused` and `refusal_trigger`, `citations` (citation number, doc id, title, section path, page, excerpt), `retrieved` passages with dense/BM25/RRF scores, the `guardrail` trace (valid/dropped labels, attribution mode, sentence table), `raw_answer`, `latency`/`timings_ms`, `provider`, and the mode's `variant`/`top_k`.

Validation: a blank/whitespace question returns **400** (`Please type a question.`); a missing question, a question over 500 characters or an unknown mode returns **422** (Pydantic). A missing/unconfigured LLM key returns **503** with a readable detail; upstream LLM failures return **502**.

---

## 7. Command-line tools

Run everything from the project root with `py` (`python3` outside Windows). Export `GROQ_API_KEY` (or create `.env` / `.groq_key`) before the scripts that generate answers.

```powershell
# Ask a question with the same pipeline as the web app
py scripts/ask.py "What is the minimum insurance cover under CIF?"
py scripts/ask.py --mode baseline "How should a wool sweater be washed?"
py scripts/ask.py --json "What are the MOQs for woven styles?"

# Evaluation (retrieval ablation + 15 questions x baseline/improved answers)
py scripts/evaluate.py --no-llm          # retrieval ablation only, ~30 s, no API calls
py scripts/evaluate.py --mode both       # full run, ~5–6 min with Groq (paced 9 s); rewrites reports/evaluation.json
py scripts/evaluate.py --mode improved --provider gemini   # evaluate another hosted provider (needs its key)
py scripts/evaluate.py --pace 0          # disable the default Groq free-tier pacing
py scripts/rescore.py                    # dry-run re-score of saved answers against evaluation/questions.json
py scripts/rescore.py --write --note "why"  # apply the re-score, logging the diff under "rescoring" in the report

# Rebuild the demo knowledge base / indexes (not needed for the demo)
py scripts/build_kb.py                   # render data/corpus/ (PDF + TXT + manifest)
py scripts/build_index.py                # embed and write data/index/ (baseline + improved FAISS)

# Tests and live checks (server must be running on 127.0.0.1:8010 for the last two)
py -m pytest -q tests/test_core.py
py scripts/check_api.py                  # 15 API checks incl. 3 live chat turns -> reports/api_checks.json (~10–15 s)
py scripts/capture_screenshots.py        # 16 screenshots + reports/ui_checks.json (~30–60 s, 4 live chat turns)
```

Useful `scripts/evaluate.py` options: `--questions PATH`, `--out PATH`, `--mode both|baseline|improved`, `--provider groq|gemini|openai|auto`, `--pace SECONDS`, `--no-llm`, `--skip-rerank` (skip the cross-encoder variant), `--limit N`.

---

## 8. Rebuilding from scratch

The committed `data/corpus`, `data/index` and `reports/evaluation.json` are regenerated by these scripts (Groq runs at temperature 0; hosted answers can still vary slightly between runs):

```powershell
py scripts/build_kb.py          # 9 documents → data/corpus (7 PDF, 2 TXT, 18 pages, 35,100 chars)
py scripts/build_index.py       # baseline 61 chunks + improved 105 chunks → FAISS + chunks + index_meta.json
py scripts/evaluate.py --no-llm # ≈ 30 s: retrieval ablation across 4 variants (uses the cross-encoder once)
# make sure GROQ_API_KEY is set (env var, .env or .groq_key)
py scripts/evaluate.py --mode both   # ≈ 5–6 min: ablation + 30 Groq answers, paced 9 s → reports/evaluation.json
py -m uvicorn app:app --host 127.0.0.1 --port 8010   # in a second terminal
py scripts/capture_screenshots.py    # ≈ 30–60 s: docs/screenshots/*.png + reports/ui_checks.json
```

Notes:

- `build_kb.py` typesets the PDFs from `scripts/kb_docs.py` with ReportLab, so the whole corpus is reviewable as Python source.
- Re-running `evaluate.py` **overwrites** `reports/evaluation.json`. Groq runs at temperature 0, so answers should be very close across runs, but a hosted model can change slightly with provider-side updates and latency varies by network/region. Pacing sleeps happen **outside** the timed pipeline call, so `latency_ms` reflects retrieval + one API call, not rate-limit waiting; `settings.pace_seconds` records the pace used.
- **Free-tier pacing:** Groq allows 8,000 tokens/minute on the free tier used here. With ~900 tokens per RAG answer, 30 back-to-back answers would exceed that, so `evaluate.py` waits 9 seconds between answers when the provider is Groq (override with `--pace`; pass `--pace 0` if your account has higher limits). The client also retries 429 responses automatically.
- If you refine `evaluation/questions.json`, `scripts/rescore.py --write --note "…"` re-applies the deterministic scoring to the saved answers without re-running the model and records the exact diff under `rescoring`.
- A fresh Groq key may have a different daily quota or model list; set `SOOTRA_GROQ_MODEL` (and `SOOTRA_GROQ_BASE_URL` if needed) to match your account.

---

## 9. Knowledge base

`data/corpus/` holds a **demo handbook** written for this assignment — seven typeset PDFs and two plain-text notes — designed to exercise real RAG behaviour: exact figures, tables, cross-references, multi-part questions and topics that are deliberately absent (consulting fees, supplier bank details, CO₂ savings, current tax rates).

| # | Document (doc id) | File | Pages |
|---|---|---|---|
| 1 | Fibre Selection Guide (`fibre_selection`) | `01_fibre_selection_guide.pdf` | 3 |
| 2 | Fabric Care and Washing Guide (`care_washing`) | `02_fabric_care_and_washing.pdf` | 2 |
| 3 | Dyeing, Printing and Colour Management (`dyeing_printing`) | `03_dyeing_printing_colour.pdf` | 2 |
| 4 | Quality Inspection and Defect Classification (`quality_inspection`) | `04_quality_inspection_and_defects.pdf` | 2 |
| 5 | Labelling and Market Compliance Notes (`labelling_compliance`) | `05_labelling_and_market_compliance.pdf` | 3 |
| 6 | Export Documentation and Logistics (`export_logistics`) | `06_export_documentation_and_logistics.pdf` | 2 |
| 7 | Sustainability Claims and Certifications (`sustainability_certifications`) | `07_sustainability_and_certifications.pdf` | 2 |
| 8 | Supplier Onboarding, Sampling and Lead Times (`supplier_onboarding`) | `08_supplier_onboarding_and_lead_times.txt` | 1 |
| 9 | Glossary and Abbreviations (`glossary`) | `09_glossary_and_abbreviations.txt` | 1 |

**Total:** 7 PDF + 2 TXT, 18 pages, 35,100 extracted characters. Baseline index: 61 fixed 700-character chunks (avg 110.9 words). Improved index: 105 heading-section passages (avg 50.5 words, 9–102 words, every passage carries its section path and page). Embeddings are 384-d MiniLM vectors computed locally.

> **Disclaimer** (also stored in `data/corpus/manifest.json` and shown in the API): *Demo knowledge-base document prepared for the LabhTex AI/ML Engineer assignment (Project 2). Figures and tolerances are illustrative; verify current standards and regulations with a qualified adviser before commercial use.*
>
> The corpus is not LabhTex proprietary material, and standards/regulation figures (ISO, AATCC, ASTM, GOTS, GRS, EU/US labelling, Incoterms) are simplified for the exercise. To use Sootra with real documents, drop PDFs/TXT files into `data/corpus/`, regenerate `manifest.json` (or adapt `build_kb.py`), and run `build_index.py` — the pipeline itself reads files generically.

---

## 10. Evaluation summary

Full details: [`docs/IMPROVEMENT.md`](docs/IMPROVEMENT.md) and the machine-readable `reports/evaluation.json` (rendered in the app's **Evaluation** view). Evaluation run: **2026-12-26T06:41:35Z**, runtime **317.5 s**, provider **Groq · `openai/gpt-oss-120b`** (free tier, temperature 0, `reasoning_effort=low`), MiniLM embedder local, 9 s pacing between answers outside the timed call. The report also records a post-run deterministic re-score (`rescoring`, 2026-12-26T06:45:02Z, no new model calls) — see [`docs/IMPROVEMENT.md`](docs/IMPROVEMENT.md) §7.

**Answering modes on the same 15 questions** (11 answerable: Q01–Q11; 4 unanswerable: Q12–Q15)

| Metric | Baseline | Improved | Change |
|---|---|---|---|
| Pass rate — all 15 | 6/15 · 40.0% | **14/15 · 93.3%** | +53.3 pts |
| Pass rate — answerable | 2/11 · 18.2% | **10/11 · 90.9%** | +72.7 pts |
| Pass rate — unanswerable (refused, 0 citations) | 4/4 · 100.0% | **4/4 · 100.0%** | 0.0 pts |
| Fact coverage (mean) | 91.4% | 95.5% | +4.1 pts |
| Full fact coverage (all facts in answer) | 7/11 · 63.6% | 10/11 · 90.9% | +27.3 pts |
| Answers citing a gold source | 3/11 · 27.3% | 11/11 · 100.0% | +72.7 pts |
| Citation precision (document level) | 27.3% | 100.0% | +72.7 pts |
| Gold-doc recall of citations | 24.2% | 90.9% | +66.7 pts |
| False answers on unanswerable questions | 0 | 0 | 0 |
| Citations per answerable answer | 0.45 | 1.73 | +1.27 |
| Mean / median latency (retrieval + Groq call) | 1.57 s / 1.43 s | 1.35 s / 1.29 s | −0.22 s / −0.14 s |

**Improved mode passes Q01–Q06, Q08–Q11 and Q12–Q15; it fails only Q07.** In Q07, hybrid retrieval missed the `labelling_compliance` passage that names **EN ISO 3758** and ranked the sample T-shirt care label first; the model copied the sample's “iron at medium heat (150 °C)” instead of the cotton rule (“high heat, up to 200 °C”) from the correct passage at rank 3, and did not name the symbol system. The evaluation's `must_exclude` (“150 °C”) catches the contradiction; the runtime guardrail cannot.

**Baseline (same Groq model, raw output, dense top-4) passes Q04, Q10 and Q12–Q15.** On Q01–Q03, Q05 and Q06 it states every required fact but writes citations with full-width brackets or reference artifacts (`【2】`, `【1†L2-L4】`) instead of the requested `[n]` labels, so its raw output carries zero parseable citations and fails the citation requirement. Q07 lacks EN ISO 3758; Q08 invents “6 months” instead of 55–75 days; Q09 and Q11 answer the first half correctly and then decline the second detail (“not mentioned in the provided passages” / “do not specify”), which the scorer records as a refusal on answerable questions. The baseline also refuses all four unanswerable questions, in its own words (“I do not know.”).

**Retrieval ablation** (context before generation, 11 answerable questions; provider-independent and deterministic)

| Variant | Chunks | Top-k | Fact recall | Full-fact recall | Gold-doc hit | MRR |
|---|---|---|---|---|---|---|
| `dense_fixed` (baseline) | fixed (61) | 4 | 91.4% | 63.6% | 83.3% | 0.894 |
| `dense_structured` | section (105) | 6 | 90.9% | 72.7% | 87.9% | 0.894 |
| `hybrid_structured` (improved) | section (105) | 6 | **97.7%** | **90.9%** | **90.9%** | 0.939 |
| `hybrid_rerank` (measured, not shipped) | section (105) | 6 | 95.5% | 81.8% | 86.4% | **0.955** |

**Improvements shipped:** section-aware chunking · hybrid dense+BM25 retrieval fused with RRF · constrained prompt with a worked example and `[S#]` labels · fail-closed citation guardrail with deterministic attribution fallback. **Measured and rejected:** cross-encoder reranking (better MRR, worse full-fact recall). **Implemented as configuration:** hosted Groq default (evaluated here) and Gemini / OpenAI alternatives (not evaluated without keys).

---

## 11. Tests and UI checks

- **`pytest`:** 25 tests in `tests/test_core.py` — all pass in about 5–6 s warm (35 s on a cold start) on this machine. They use a fake LLM, a fake embedder and a mocked `httpx.post`, so no network call or model weights are needed. Coverage: chunking (fixed + section-aware), BM25, prompt construction, citation parsing and refusal detection, the guardrail (explicit labels, unattributed drafts, auto-attribution, unsupported draft, `no_content` short-label refusal, valid citations), baseline raw output, pipeline validation, evaluation scoring, persisted indexes, provider resolution (Groq default, env precedence, `auto` order Groq → Gemini → OpenAI, errors for missing keys / `local`) and a mocked Groq request (endpoint, `Authorization`, payload incl. `reasoning_effort=low`, 429 retry with `Retry-After`).
- **Live API checks:** 15/15 passed against the running Groq-backed server — see `reports/api_checks.json` (SPA/static files, health `Groq · openai/gpt-oss-120b`, samples, documents, evaluation, evaluation file, four validation paths, and live improved Q03, improved Q14 refusal and baseline Q03 chat turns).
- **UI checks (Playwright):** `reports/ui_checks.json` — zero console errors, zero horizontal overflow on desktop and mobile for all views, 6 samples rendered, 9 documents listed, citation chip jumps to `src-m1-1` and flashes, 6 retrieved passages rendered, 4 ablation rows and 15 evaluation rows present, baseline shows zero citations, refusal shows zero citations, header status `Groq · openai/gpt-oss-120b`.
- **Screenshots:** 16 PNGs in `docs/screenshots/` regenerated from the final running app.

Details and timings: [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md).

---

## 12. Screenshots

All screenshots were captured from the running app at `http://127.0.0.1:8010` with `scripts/capture_screenshots.py` and the final committed code/report, with the Groq-backed server.

| File | What it shows |
|---|---|
| `01-chat-welcome.png` | Chat welcome: mode switch, welcome card (hosted language model), knowledge-base summary, documents, sample questions |
| `02-chat-answer-source.png` | **Improved answer to Q01** with validated `[S1]` (explicit label), source card (document, section, page, excerpt) |
| `03-chat-citation-jump.png` | Clicking a citation chip scrolls to and flashes the matching source card |
| `04-chat-retrieval-details.png` | Expanded retrieval & guardrail details for the answer: retrieved passages with dense/BM25/RRF scores, guardrail trace, raw draft (element capture) |
| `05-chat-baseline-mode.png` | **Baseline mode** answering Q05: raw output with full-width `【…】` citations that are not counted, guardrail-off notice, document name shown |
| `06-chat-insufficient-information.png` | **Unanswerable Q12 in improved mode**: canonical insufficiency panel, trigger `llm_refusal`, zero citations |
| `07-evaluation-overview.png` | Evaluation view: hero with model/run chips, rescoring chip, completion banner, six KPI cards (before → after) |
| `08-evaluation-question-detail.png` | Per-question detail: Q05 baseline vs improved answers, fact checks, citations (baseline FAIL — facts complete but full-width citation not counted; improved PASS with explicit `[S1][S2]`) |
| `09-evaluation-full.png` | Full-page Evaluation view (all sections and questions) |
| `10-method-full.png` | Full-page Method view |
| `11-method-flow.png` | Method view: pipeline flow (Groq · gpt-oss-120b) and evidence cards hydrated from the report |
| `12-mobile-welcome.png` | Mobile (390×844) welcome — viewport capture |
| `13-mobile-samples.png` | Mobile sample questions above the sticky composer |
| `14-mobile-chat-answer.png` | Mobile Q05 improved answer with two source cards |
| `15-mobile-chat-sources.png` | Mobile scrolled to a source card |
| `16-mobile-evaluation.png` | Mobile Evaluation view (KPI cards) |

Example screenshots:

| | |
|---|---|
| ![Cited answer](docs/screenshots/02-chat-answer-source.png) | ![Insufficient information](docs/screenshots/06-chat-insufficient-information.png) |
| ![Evaluation overview](docs/screenshots/07-evaluation-overview.png) | ![Baseline mode](docs/screenshots/05-chat-baseline-mode.png) |

---

## 13. Project structure

```text
LabhTex-Project2/
├── app.py                       FastAPI app: SPA + JSON API (port 8010)
├── sootra/
│   ├── config.py                Paths, models, prompts, thresholds, refusal text, .env/.groq_key loader
│   ├── documents.py             PDF (pypdf) / TXT extraction
│   ├── chunking.py              Fixed-size baseline chunks + section-aware passages
│   ├── bm25.py                  In-house BM25 index
│   ├── embeddings.py            MiniLM embedder via transformers
│   ├── index.py                 FAISS IndexFlatIP wrappers, retrieval helpers
│   ├── llm.py                   Groq (default), Gemini and OpenAI providers, retry helper, resolution
│   ├── rag.py                   Retrieval → prompt → generation → guardrail → answer
│   └── evaluation.py            Retrieval metrics + answer scoring
├── scripts/
│   ├── kb_docs.py               Source text of the demo handbook
│   ├── build_kb.py              Render PDFs/TXT + manifest.json
│   ├── build_index.py           Embed & write baseline/improved indexes
│   ├── ask.py                   One-question CLI
│   ├── evaluate.py              Retrieval ablation + baseline/improved evaluation (with --pace)
│   ├── rescore.py               Deterministic re-score of saved answers (+ audit note)
│   ├── check_api.py             Live API smoke checks → reports/api_checks.json
│   └── capture_screenshots.py   Playwright screenshots + UI checks
├── web/
│   ├── index.html, styles.css, app.js   Single-page app (Chat / Evaluation / Method)
│   ├── fonts/                   Bundled Fraunces + Manrope woff2
│   └── favicon.svg
├── data/
│   ├── corpus/                  9 documents (7 PDF, 2 TXT) + manifest.json
│   └── index/                   baseline & improved: .faiss, _emb.npy, _chunks.json, index_meta.json
├── evaluation/questions.json    15 questions with gold docs, fact groups, exclusions, notes
├── reports/
│   ├── evaluation.json          Full evaluation report (rendered by the app)
│   ├── api_checks.json          Live API smoke-test results
│   └── ui_checks.json           Playwright UI check results
├── docs/
│   ├── ARCHITECTURE.md          Mermaid diagrams: context, pipelines, sequence, guardrail, API
│   ├── IMPROVEMENT.md           Improvements, ablation, before/after, honest review
│   ├── TEST_RESULTS.md          Test/API/UI/evaluation results
│   └── screenshots/             16 PNGs
├── tests/test_core.py           25 pytest tests
├── requirements.txt
├── .env.example                 Environment variable template
├── pytest.ini                   Test paths and warning filters
├── .gitignore                   Ignores .env, .groq_key, caches
└── README.md
```

---

## 14. Architecture

Full diagrams (Mermaid: system context, repository map, offline build pipeline, online request pipeline, sequence diagram, retrieval variants, guardrail state diagram, evaluation design, API contract, frontend architecture) are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
    subgraph Offline["Offline build (once)"]
        D["9 documents<br/>7 PDF · 2 TXT"] --> E["Extract text<br/>(pypdf)"]
        E --> C1["Baseline chunks<br/>fixed 700 chars · 61"]
        E --> C2["Improved passages<br/>section-aware · 105"]
        C1 --> V1[("FAISS dense<br/>baseline")]
        C2 --> V2[("FAISS dense<br/>improved")]
        C2 --> B["BM25 index<br/>improved"]
    end

    subgraph Online["Online request"]
        Q["Question"] --> R1["Dense top-12<br/>(FAISS cosine)"]
        Q --> R2["BM25 top-12"]
        R1 --> F["RRF fusion k=60<br/>→ top-6"]
        R2 --> F
        F --> P["Sootra prompt<br/>passages + worked example"]
        P --> L["LLM · hosted Groq API<br/>openai/gpt-oss-120b<br/>(or Gemini / OpenAI)"]
        L --> G{"Guardrail<br/>fail-closed"}
        G -- "valid [S#] / attributed" --> A["Answer + Source: [S#]<br/>source cards"]
        G -- "refusal / unsupported" --> R["Canonical insufficient-<br/>information message"]
    end

    V2 --> R1
    B --> R2
```

**Guardrail (improved mode only, `sootra/rag.py`):** if the model output is a refusal, the canonical `REFUSAL_TEXT` is returned with zero citations; explicit `[S#]` labels are validated against the six passages in context; drafts without usable labels go through a deterministic extractive attribution fallback (sentence content-word coverage ≥ 0.45 and a 0.12 margin over the next passage); a valid label followed by fewer than two content words triggers a `no_content` refusal; if no sentence can be attributed, the pipeline refuses (`unsupported_answer`). The trigger and attribution mode are shown in the UI and the API response. Baseline mode returns raw model text.

---

## 15. Limitations and assumptions

**Assumptions**

- The knowledge base is a **demo corpus written for this assignment**, not LabhTex internal documentation. Figures and standards references are illustrative (see the disclaimer in [§9](#9-knowledge-base)). The pipeline reads PDF and TXT files generically, so real documents can replace it.
- The 15 evaluation questions, gold documents and `must_include` / `must_exclude` patterns were written by me from the handbook text. Scoring is automatic and regex-based; it is a reproducible proxy for human judgment, not a substitute for it.
- “Local demo” assumptions: one user at a time, no authentication, no persistence of conversations (a page refresh starts a new chat), no streaming, localhost binding.
- Answer generation depends on a **hosted third-party API (Groq)**; the demo is not offline for generation. Embeddings, retrieval, the guardrail and the evaluation scorer all run locally.

**Known limitations (measured in `docs/IMPROVEMENT.md` §5)**

1. **One answerable question still fails (Q07).** Hybrid retrieval missed the `labelling_compliance` passage that names `EN ISO 3758` and ranked the sample T-shirt care label first. The model copied “iron at medium heat (150 °C)” from the sample instead of the cotton rule (“high heat, up to 200 °C”, present in the correct `care_washing` §2.1 passage at rank 3, not cited) and described the symbol system only as “the five-symbol order”. The evaluation's `must_exclude` catches the contradiction; the runtime guardrail does not.
2. **Citation verification is formal, not semantic.** When the model supplies syntactically valid `[S#]` labels, the guardrail checks range and substance (≥ 2 content words) but not whether the cited *section* supports each sentence. In this run 9 of 10 passing answerable questions cite the precise supporting section; Q08 passes while citing `fibre_selection` §2.3 Viscose (which supports only the 30 °C care) even though its “not tumble-dried / low iron” details come from the un-cited rank-3 passage §5.2 Viscose–elastane blends. Document-level citation precision (100%) therefore overstates section fidelity.
3. **Attribution fallback is lexical and was not exercised by this run.** Every answered improved response came back with explicit labels, so the deterministic fallback did not fire; it remains unit-tested as a safety net for models that forget them. It measures content-word overlap, can be fooled by shared vocabulary and does not verify numbers.
4. **Retrieval gaps.** `hybrid_structured` puts every required fact in context for 10/11 answerable questions (only Q07 misses one fact, `EN ISO 3758`). It misses a gold document on Q07 (`labelling_compliance`), Q08 and Q11 (`care_washing`; their required facts are still found in other gold documents). The dense top-4 baseline also lacks the `EN ISO 3758` passage.
5. **Hosted API dependency and free-tier limits.** On the account used, Groq allows **100 requests/day and 8,000 tokens/minute per model**; the evaluator therefore paces answers 9 s apart (sleeping outside the timed call). If the daily quota is exhausted, chats fail with HTTP 502 until the quota resets or `SOOTRA_GROQ_MODEL`/key is changed. Groq's free model lineup can change (for example, some Llama models were retired during 2026); `openai/gpt-oss-120b` is the tested default and `SOOTRA_GROQ_MODEL` lets you pin another model such as `openai/gpt-oss-20b`. Without `GROQ_API_KEY` the server starts in a degraded state (Evaluation/Method views work, chat returns 503). There is no local generative fallback.
6. **Post-run rubric refinements.** After reading the saved Groq answers, scoring patterns were refined deterministically and the saved answers re-scored with no new model calls: percent patterns now allow a space before `%` (gpt-oss-120b writes “110 %”), Q04 accepts “highest to the lowest”, and Q08 accepts “not tumble-dried”. This moved improved Q04, Q05 and Q08 and baseline Q04 from FAIL to PASS (improved 11/15 → 14/15; baseline 5/15 → 6/15). Q07 remains a genuine failure. The audit is the `rescoring` block in `reports/evaluation.json` and [`docs/IMPROVEMENT.md`](docs/IMPROVEMENT.md) §7.
7. **Baseline raw output and citation format.** Baseline mode deliberately returns the model text untouched. With gpt-oss-120b it often cites with full-width brackets (`【2】`) or artifacts (`【1†L2-L4】`) instead of `[n]`; the rubric only recognises `[n]`. If those were normalised, baseline would also pass Q01, Q02, Q03, Q05 and Q06 (all facts present, cited documents in gold), i.e. 11/15. The improved pipeline's worked example and label validation make citation formatting reliable instead of accidental.
8. **Regex fact groups are a proxy.** Even after the refinements above, equivalent paraphrases can be missed, and matching a regex does not prove an answer is fully correct. Every answer was read by hand; see §3.2 and §5 of `docs/IMPROVEMENT.md`.
9. **Scale.** FAISS `IndexFlatIP` and the in-house BM25 are linear scans: ideal for a nine-document handbook, but a production corpus would need approximate indexes, metadata filters, a persistent relational store and access control.
10. **UI breadth.** The chat is single-turn, has no streaming and no answer feedback controls; the layout is responsive down to 390 px (overflow checks = 0 px on all views) but was verified on desktop Chrome with device emulation for mobile, not on physical devices.
11. **Latency scope.** Reported latency is wall-clock around one pipeline call (retrieval + Groq API call) and excludes the 9 s inter-question pacing. Hosted API latency varies with network and provider load.

---

## 16. Credits and licences

- **Fonts:** Fraunces and Manrope, bundled in `web/fonts/` under the SIL Open Font License (from Google Fonts).
- **Local models (downloaded from Hugging Face on first use, not redistributed):** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) for embeddings, and `cross-encoder/ms-marco-MiniLM-L-6-v2` (used only by the rerank ablation variant). **No local generative LLM weights are downloaded or loaded.**
- **Hosted generation:** Groq Chat Completions API (free tier), default model `openai/gpt-oss-120b` (OpenAI's open-weight gpt-oss model served by Groq); optional Google Gemini and OpenAI APIs via the same provider layer.
- **Libraries:** FastAPI, Uvicorn, Pydantic, NumPy, FAISS, PyTorch, Transformers, pypdf, ReportLab, httpx, pytest, Playwright.
- **Content and code:** written for the LabhTex AI/ML Engineer assignment, Project 2, December 2026.
