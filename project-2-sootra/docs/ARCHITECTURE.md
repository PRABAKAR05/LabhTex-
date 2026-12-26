# Sootra — Architecture

Sootra is a small, inspectable RAG (retrieval-augmented generation) system over a nine-document textile handbook. This document explains how the pieces fit together: the offline indexing pipeline, the online question-answering flow, the two modes being compared, the citation guardrail, the data and API contracts, and the design choices behind them.

Answer generation is delegated to a **hosted chat API** — Groq's free tier with `openai/gpt-oss-120b` by default — so **no local generative language model is downloaded or loaded**. The embedder (`sentence-transformers/all-MiniLM-L6-v2`, ≈ 90 MB), FAISS, BM25, the guardrail and the evaluation run locally on CPU.

---

## 1. System context

```mermaid
flowchart LR
    subgraph Offline["Offline — run once per corpus change"]
        A["data/corpus<br/>7 PDF + 2 TXT<br/>35,100 chars"] --> B["documents.py<br/>pypdf + heading parser<br/>boilerplate removed"]
        B --> C1["chunking.py · baseline<br/>700-char windows<br/>100 overlap → 61 chunks"]
        B --> C2["chunking.py · improved<br/>heading sections, ~80 words<br/>→ 105 passages"]
        C1 --> D1["MiniLM-L6-v2 (local, CPU)<br/>384-d, L2-normalised"]
        C2 --> D2["MiniLM-L6-v2 (local, CPU)<br/>384-d, L2-normalised"]
        D1 --> E1["FAISS IndexFlatIP<br/>baseline.faiss"]
        D2 --> E2["FAISS IndexFlatIP<br/>improved.faiss"]
        D2 -. "same rich text" .-> F["BM25 index<br/>built lazily at load"]
    end

    subgraph Online["Online — every question"]
        Q["User question"] --> G["MiniLM query embedding<br/>384-d, L2-normalised (local)"]
        G --> H["Baseline retrieval<br/>FAISS dense top-4"]
        E1 --> H
        G --> I["Improved retrieval<br/>FAISS top-12 + BM25 top-12"]
        E2 --> I
        F --> I
        I --> J["Reciprocal Rank Fusion<br/>k = 60 → top-6"]
        H --> K["Prompt builder"]
        J --> K
        K --> L["Hosted LLM · HTTPS<br/>Groq API · openai/gpt-oss-120b<br/>(optional Gemini / OpenAI)"]
        L --> M{"Mode?"}
        M -- "baseline" --> N["Raw model output<br/>labels extracted, no validation"]
        M -- "improved" --> O["Guardrail<br/>refusal · label validation ·<br/>attribution fallback · fail-closed"]
        N --> P["Answer + sources + trace"]
        O --> P
    end

    subgraph UI["Interface"]
        P --> R["FastAPI  app.py<br/>/api/chat, /api/health,<br/>/api/documents, /api/evaluation"]
        R --> S["Single-page UI · web/<br/>Chat · Evaluation · Method"]
        T["reports/evaluation.json"] --> S
    end
```

The same embedding model, the same chat model (`Groq · openai/gpt-oss-120b`, temperature 0) and the same corpus are used in both modes. Only chunking, retrieval, prompt and post-processing differ.

---

## 2. Repository map

| Path | Responsibility |
|---|---|
| `sootra/config.py` | Paths, model names, env overrides (including the `.env` / `.groq_key` loader), chunk/retrieval constants, `VARIANT_INFO`, both system prompts, canonical refusal text, guardrail thresholds |
| `sootra/documents.py` | Read corpus PDF/TXT files, strip headers/footers/cover pages, split into `Block`s tagged with page and heading level |
| `sootra/chunking.py` | `chunk_fixed` (baseline) and `chunk_structured` (improved), producing `Chunk` objects with `chunk_id`, document metadata, section path, page, text and `embed_text` |
| `sootra/bm25.py` | Dependency-free Okapi BM25 (`k1=1.5`, `b=0.75`), Unicode tokenizer, stopwords |
| `sootra/embeddings.py` | `Embedder` (MiniLM bi-encoder via `transformers`, mean pooling, L2 norm), `Reranker` (ms-marco cross-encoder, ablation only) |
| `sootra/index.py` | FAISS `IndexFlatIP` build/load, persistence helpers, `SearchIndex` (`search_dense`, `search_bm25`, `search_hybrid` with RRF), `ScoredChunk` |
| `sootra/llm.py` | `GroqLLM` (default; OpenAI-compatible REST), `GeminiLLM`, `OpenAILLM` via `httpx`; shared `_post_json` retry helper; `resolve_provider` / `build_llm`. No local LLM class |
| `sootra/rag.py` | `RagPipeline`: retrieval variants, prompt formatting, `answer()` for baseline and improved, refusal detection, citation validation, attribution fallback |
| `sootra/evaluation.py` | Text normalisation, fact-group and exclusion matching, retrieval metrics, answer scoring, summaries |
| `scripts/kb_docs.py` | Source text of the nine demo documents |
| `scripts/build_kb.py` | Renders 7 PDFs (ReportLab) + 2 TXT files + `data/corpus/manifest.json` |
| `scripts/build_index.py` | Loads documents, builds both chunk sets, embeds, writes FAISS/npy/JSON and `data/index/index_meta.json` |
| `scripts/evaluate.py` | Runs the four-variant retrieval ablation and answers all 15 questions in both modes (paced for Groq's free tier); writes `reports/evaluation.json` incrementally |
| `scripts/ask.py` | CLI for a single question (`--mode baseline|improved`, `--provider groq|gemini|openai|auto`, `--json`) |
| `scripts/rescore.py` | Deterministic re-score of the saved answers in `reports/evaluation.json` against the current `evaluation/questions.json` (no model calls); `--write` logs the exact field diff under `rescoring` |
| `scripts/check_api.py` | Live API smoke checks against a running server (static app, all GET endpoints, validation paths, 3 chat turns); writes `reports/api_checks.json` |
| `scripts/capture_screenshots.py` | Playwright script: drives the live UI, captures 16 screenshots (desktop, element, viewport-only mobile), checks UI invariants, writes `reports/ui_checks.json` |
| `app.py` | FastAPI backend serving the SPA and JSON endpoints; loads the embedder and indexes at import; initialises the LLM provider (degrades gracefully without a key); serialises chat requests with a lock |
| `web/index.html`, `web/styles.css`, `web/app.js`, `web/fonts/` | Offline SPA: Chat, Evaluation and Method views; no build step, no CDN |
| `evaluation/questions.json` | 15 test questions (6 single-source, 5 multi-source, 4 unanswerable) with gold docs, fact-group regexes, optional `must_exclude`, notes, sample flags |
| `data/corpus/` | Demo handbook: 9 files + `manifest.json` (titles, pages, checksums, disclaimer) |
| `data/index/` | Persisted indexes per mode (`*.faiss`, `*_emb.npy`, `*_chunks.json`) and `index_meta.json` |
| `reports/` | `evaluation.json` (evidence for every number in the docs and UI), `api_checks.json` (live API smoke checks) and `ui_checks.json` (Playwright UI checks) |
| `tests/test_core.py` | 25 fast unit/integration tests covering chunking, BM25, prompts, citations, attribution, guardrail refusals, scoring, provider resolution, a mocked Groq request/retry and the persisted indexes |
| `docs/` | `ARCHITECTURE.md`, `IMPROVEMENT.md`, `TEST_RESULTS.md`, `screenshots/` (16 PNGs) |
| root | `README.md` (setup, configuration, demo walkthrough, results), `requirements.txt`, `.env.example`, `.gitignore`, `pytest.ini`, `app.py` |

---

## 3. Offline pipeline — building the knowledge base

### 3.1 Corpus

The corpus is a demo textile handbook written for this assignment (`scripts/kb_docs.py`): general textile knowledge and realistic workplace procedures, with figures that are **illustrative** and a disclaimer in `manifest.json` saying so.

| # | Document | Format | Pages | Topics |
|---|---|---|---|---|
| 01 | Fibre Selection Guide | PDF | 3 | Cotton, linen, viscose, wool, silk, synthetics; weight/shrinkage guidance |
| 02 | Fabric Care and Washing Guide | PDF | 2 | Care symbols, washing temperatures, drying/ironing, stain first aid, storage |
| 03 | Dyeing, Printing and Colour Management | PDF | 2 | Colour measurement, fastness test methods, dye classes, lab dips |
| 04 | Quality Inspection and Defect Classification | PDF | 2 | Four-point system, AQL sampling, defect categories |
| 05 | Labelling and Market Compliance Notes | PDF | 3 | EU/US/India labelling rules, care symbols, fibre names |
| 06 | Export Documentation and Logistics | PDF | 2 | Documents, HS chapters, Incoterms, insurance, lead times |
| 07 | Sustainability Claims and Certifications | PDF | 2 | GOTS, GRS/RCS, OCS, BCI, recycled claims |
| 08 | Supplier Onboarding, Sampling and Lead Times | TXT | 1 | Sample process, MOQs, production lead times, payment terms |
| 09 | Glossary and Abbreviations | TXT | 1 | Terms and abbreviations incl. CIF/FOB/CMT, AQL, GSM, OEC |

**Totals:** 7 PDF + 2 TXT, 18 pages, 35,100 source characters. `scripts/build_kb.py` regenerates the PDFs and TXT files deterministically and writes SHA-256 checksums into `manifest.json`.

### 3.2 Parsing

`sootra/documents.py` turns each file into a flat list of `Block(kind, text, page)`:

- **PDF:** `pypdf` extracts text page by page. Lines are cleaned (non-breaking spaces, control chars, list bullets) and boilerplate headers/footers (`SOOTRA · TEXTILE KNOWLEDGE HANDBOOK`, `Document N · Page X`, etc.) are dropped. Numbered lines that look like headings (`^\d+(\.\d+){0,2}\.?\s+[A-Z]…`, short, not ending in punctuation) become `h1`/`h2` blocks. Material before the first heading (cover, disclaimer) is discarded.
- **TXT:** Markdown-style `## ` / `### ` headings become `h1`/`h2`; paragraphs become text blocks.

### 3.3 Two chunkings

| | Baseline (`chunk_fixed`) | Improved (`chunk_structured`) |
|---|---|---|
| Unit | Sliding character window over the flattened document text | One passage at a time, inside a single heading section |
| Size | 700 characters with 100-character overlap, cut at a word boundary | Sentences packed to a target of 80 words, soft cap around 95, hard cap 105 words; long sentences are split |
| Metadata | Document title, page of the first window character, no section | Document title, filename, `section` (last heading), `section_path` (e.g. `2. Natural cellulosic fibres › 2.1 Cotton`), page of the first sentence |
| Embedded text | Raw window | `Title — Section › Sub-section\n<text>` |
| Result | 61 chunks (avg 110.9 words; 51–132) | 105 passages (avg 50.5 words; 9–102; every passage has a section path and page) |

The two top-k values are chosen to give both modes roughly the same context budget: baseline 4 × ~111 words, improved 6 × ~51 words. This keeps the comparison fair to the baseline.

### 3.4 Indexing

`scripts/build_index.py` (≈ 22 s on CPU):

1. Loads the 9 documents.
2. Builds both chunk sets.
3. Embeds `embed_text` with `sentence-transformers/all-MiniLM-L6-v2` (mean pooling, L2 normalisation, `max_length=256`, float32).
4. Adds the normalised vectors to a FAISS `IndexFlatIP`. With ≤ 105 vectors this is exact cosine search — no approximate recall loss.
5. Saves `data/index/{baseline,improved}_chunks.json`, `*_emb.npy`, `*.faiss` and `index_meta.json` (chunk counts, word-length stats, dim, build time, model names).

Only MiniLM is downloaded from Hugging Face (≈ 90 MB, cached by `transformers`). No local generative model weights are fetched. The BM25 index is **not** persisted: `SearchIndex.bm25` builds it lazily from the improved chunks' `embed_text` (title + section path + text), so dense and lexical retrieval see the same enriched passage.

---

## 4. Online pipeline — answering a question

### 4.1 Request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant U as Browser (web/app.js)
    participant A as FastAPI app.py
    participant P as RagPipeline
    participant E as Embedder (MiniLM, local)
    participant V as FAISS + BM25 (local)
    participant L as Hosted LLM (Groq API)
    participant G as Guardrail (local)

    U->>A: POST /api/chat {question, mode}
    A->>A: validate (Pydantic): 1..500 chars, mode in {baseline, improved}
    A->>P: answer(question, mode)  [inside _chat_lock]
    P->>E: encode_query(question)
    alt baseline
        P->>V: FAISS dense top-4 (fixed chunks)
    else improved
        P->>V: FAISS dense top-12 + BM25 top-12 (section passages)
        P->>P: Reciprocal Rank Fusion (k=60) → top-6
    end
    V-->>P: ScoredChunk list (scores, ranks, page, section)
    P->>P: build_messages → system prompt + context + question
    P->>L: HTTPS POST /chat/completions (temperature 0)
    Note over L: retry on 429/5xx/network<br/>with backoff and Retry-After
    L-->>P: raw draft
    alt baseline
        P->>P: detect refusal only; extract [n] labels; return raw text
    else improved
        P->>G: refusal? valid [S#] labels? otherwise attribute_answer()
        G-->>P: final answer + citations + guardrail trace
    end
    P-->>A: response dict
    A-->>U: JSON (answer, citations, retrieved, guardrail, timings, provider)
```

`_chat_lock` serialises chat requests so that parallel tabs or a quick second question cannot burst through Groq's free-tier rate limits (and so request traces do not interleave). Retrieval, `/api/health`, `/api/documents`, `/api/samples` and `/api/evaluation` do not take the lock.

**When no LLM key is configured** `app.py` catches the `LLMError` at import: `pipeline` is `None`, `/api/health` reports `status: "degraded"` with `llm.provider: "unconfigured"` and `llm.label: "LLM key missing · set GROQ_API_KEY"`, the Evaluation and Method views still work, and `POST /api/chat` returns **503** with the setup message. The embedder and indexes are still loaded so the condition is visible on the first request rather than at startup.

### 4.2 Retrieval variants

`sootra/rag.py::RagPipeline.retrieve(question, variant, top_k)` supports four variants, all registered in `config.VARIANT_INFO`:

| Variant | Chunks | Retrieval | Top-k | Shipped as |
|---|---|---|---|---|
| `dense_fixed` | baseline (61) | FAISS dense only | 4 | **baseline mode** |
| `dense_structured` | improved (105) | FAISS dense only | 6 | ablation only |
| `hybrid_structured` | improved (105) | dense top-12 + BM25 top-12, RRF k=60 | 6 | **improved mode** |
| `hybrid_rerank` | improved (105) | hybrid as above, then cross-encoder `ms-marco-MiniLM-L-6-v2` re-scores the 12 candidates | 6 | ablation only (not loaded by the app) |

**Reciprocal Rank Fusion:** for each candidate, `rrf = Σ_r 1 / (k + rank_r)` with `k = 60` over the dense and BM25 rankings. Ties break by dense rank. RRF needs no score calibration between cosine similarity and BM25.

### 4.3 Prompts and context format

Both modes receive retrieved passages; formatting and instructions differ.

**Baseline** (`BASELINE_SYSTEM_PROMPT`):

> You are a helpful textile knowledge assistant. Use the numbered context passages to answer the question in under 90 words. Mention the passage number in square brackets, like [1], when you use a passage. If the context does not contain the answer, say that you do not know.

User message: `Context passages:\n[1] Title: text\n…\n\nQuestion: …` (no worked example, no trailing `Answer:` cue).

**Improved** (`IMPROVED_SYSTEM_PROMPT`):

> You are Sootra, a textile knowledge assistant. Answer the question using ONLY the context passages. Be concise, and keep numbers, units and names exactly as written. End every answer with the passage labels you used, like Source: [S2] or Source: [S2][S4]. If the context does not contain the answer, reply exactly: "The available documents do not contain enough information to answer this question."
>
> Example:
> Context:
> [S1] Care Guide — Wool: Hand wash wool at 30 °C and dry it flat.
> [S2] Care Guide — Cotton: Machine wash cotton at 40 °C.
> Question: How should wool be washed?
> Answer: Hand wash wool at 30 °C and dry it flat. Source: [S1]

User message:

```
Context:
[S1] <doc title> — <section path>: <text>
…
[S6] <doc title> — <section path>: <text>

Question: <question>
```

Prompt design notes (originally shaped on a small local model, and they transferred well to the hosted Groq model):

- Labels `[S1]…[S6]` cannot be confused with numbers in the text (temperatures, GSM ranges, ISO codes), unlike `[1]`.
- **One worked example anchors the output shape better than a rule alone.** With `openai/gpt-oss-120b`, the baseline prompt's bare instruction (“mention the passage number in square brackets, like [1]”) often produced full-width citations (`【2】`) or reference artifacts (`【1†L2-L4】`) instead of `[n]`. The improved prompt's worked example shows the exact `Source: [S#]` format, and in the Groq evaluation **every answered improved response** used valid `[S#]` labels (no fallback attribution was needed).
- Long rule lists, per-sentence citation formats and “quote only” instructions produced echoing or degenerate text on the earlier 0.5B model, so they were deliberately not added back.
- There is no trailing `Answer:` in the user message; the model answers directly.

### 4.4 The improved guardrail (fail-closed)

```mermaid
stateDiagram-v2
    [*] --> Draft: Hosted LLM returns raw text
    Draft --> RefuseLLM: refusal detected (canonical text or regex)
    Draft --> RefuseEmpty: empty draft
    Draft --> Sanitize: non-empty, not a refusal
    Sanitize --> RefuseNoContent: valid [S#] label exists but answer has < 2 content words
    Sanitize --> Citable: valid labels exist and answer has content
    Sanitize --> Attribute: no valid label in range
    Attribute --> RefuseUnsupported: any factual sentence below 0.45 coverage
    Attribute --> Citable: all sentences supported (labels appended, marked auto)
    Citable --> [*]: answer + inline labels + source cards
    RefuseLLM --> [*]: canonical refusal, no citations
    RefuseEmpty --> [*]: canonical refusal, no citations
    RefuseNoContent --> [*]: canonical refusal, no citations
    RefuseUnsupported --> [*]: canonical refusal, no citations
```

Step by step for **improved** mode (`sootra/rag.py::answer`):

1. **Empty draft** → canonical refusal, trigger `empty_answer`.
2. **Refusal detection** (`detect_refusal`): exact canonical refusal or 13 regex families (“do(es) not contain enough information”, “not mentioned in the documents”, “I don’t know”, “cannot find”, “outside the scope”, …). Any refusal → the response text is replaced by the exact `REFUSAL_TEXT`, zero citations, trigger `llm_refusal`, attribution `model_refusal`. In the Groq evaluation all four unanswerable questions (Q12–Q15) took this path; baseline also refused them, in its own words (“I do not know.”).
3. **Citation labels** (`sanitize_citations`): square-bracket numbers `[S3]`, `[3]`, `[S1, S3]` are extracted. Labels out of range (`[S9]` when 6 passages were retrieved) are removed from the text and recorded in `dropped_citations`. If valid labels remain, the answer is checked for substance: at least two content words must remain after the labels are removed (so `[1] 1000000` or a bare `[S1]` is refused with trigger `no_content`). Otherwise the explicit labels are accepted, the citations are the passages with those ranks, and attribution is `explicit`.
4. **Attribution fallback** when no valid label exists:
   - Split the draft into sentences; sentences with fewer than 3 content words are ignored.
   - For each remaining (“factual”) sentence, compute coverage against each retrieved passage: `|content_words(sentence) ∩ content_words(passage.embed_text)| / |content_words(sentence)|`. Content words are lower-cased alphanumeric tokens minus BM25 stopwords and a small extra list (`according`, `answer`, `source`, `passage`, `document`, …).
   - A sentence is supported by a passage if coverage ≥ **0.45**. All passages within **0.12** of the sentence's best coverage (and ≥ 0.45) are cited for that sentence.
   - Every factual sentence must be supported and there must be at least one factual sentence. Then the labels of all chosen passages are appended as `Source: [S1][S3]` and attribution is recorded as `auto`.
   - Otherwise the draft is refused with trigger `unsupported_answer`, attribution `attempted_failed`, and the sentence-level trace is saved in `guardrail.sentences` for inspection.

**In the Groq run the fallback was never needed:** every answered improved response came back with explicit, valid labels (all 11 answerable questions; 19 citations in total, every cited document in the gold set). The fallback stays in the code, covered by unit tests, as a safety net for weaker models or future prompt changes. It checks lexical overlap only — it does not verify numbers, and it does not fire when explicit labels are present.

**Baseline** deliberately applies no guardrail: a refusal is only flagged if the model happens to produce one, labels are extracted when present (ASCII `[n]` only), and the raw text is returned. With Groq this is what surfaces the full-width citation problem and the partial-answer refusals in Q09/Q11.

Every response includes a `guardrail` object:

```json
{
  "checked": true,
  "valid_citations": [2, 1],
  "dropped_citations": [],
  "attribution": "explicit",
  "sentences": []
}
```

or, for an auto-attributed answer, `attribution: "auto"` with a `sentences` list of `{sentence, best_rank, best_coverage, chosen, supported}`.

### 4.5 LLM providers

Configuration is read at import time: `.env` (`KEY=VALUE`) and `.groq_key` (bare key or `KEY=VALUE`) in the project root are loaded into the environment if the variable is not already set; real environment variables always win.

| Provider | When selected | Default model | Notes |
|---|---|---|---|
| **`groq`** (default) | `SOOTRA_LLM_PROVIDER` unset → `groq`; explicit `--provider groq`; or `auto` with `GROQ_API_KEY` | `openai/gpt-oss-120b` | OpenAI-compatible REST: `POST {SOOTRA_GROQ_BASE_URL}/chat/completions` (default `https://api.groq.com/openai/v1`), `Authorization: Bearer $GROQ_API_KEY`, `temperature: 0`. For `openai/gpt-oss*` models it sends `reasoning_effort: "low"` (override with `SOOTRA_GROQ_REASONING_EFFORT`) and `max_tokens = answer_budget + 600` (default 140 + 600) so hidden reasoning has headroom beyond the answer. ≈ 1–2 s per answer here. |
| `gemini` | `auto` if `GEMINI_API_KEY` or `GOOGLE_API_KEY` is set, or forced | `gemini-2.5-flash` | REST `generateContent` with `temperature: 0`, `maxOutputTokens: 140`; system instruction + single user turn; same retry helper. **Not called live** in this evaluation (no key). |
| `openai` | `auto` if `OPENAI_API_KEY` is set, or forced | `gpt-4o-mini` | Chat Completions with `temperature: 0`, `max_tokens: 140`; same retry helper. **Not called live** (no key). |

**Resolution order:** explicit argument (`--provider` / `build_llm(provider)`) → `SOOTRA_LLM_PROVIDER` environment variable → `groq`. `auto` (argument or env) picks the first provider with a key in the order **Groq → Gemini → OpenAI** and raises `NO_KEY_MESSAGE` if none is present. Any unknown value (including the old `local`) raises `LLMError` — there is no local generative provider in this version.

**Retries (`_post_json`):** up to 6 attempts. HTTP 429 waits for `Retry-After` when the header is present, but never less than the current backoff (4, 8, 16, 30 s) and never more than 60 s. HTTP 500/502/503/504 and network errors use the backoff alone: it starts at 4 s and doubles to a 30 s cap. Each retry is logged to stderr. After the final attempt an `LLMError` is raised; `POST /api/chat` maps it to **502**.

**Rate-limit visibility:** with `SOOTRA_LOG_RATE_LIMIT=1`, each Groq response's `x-ratelimit-remaining-requests/limit-requests` and `x-ratelimit-remaining-tokens/limit-tokens` headers are logged to stderr. On the free-tier account used here the headers reported **100 requests/day and 8,000 tokens/minute per model**; the evaluation paces answers 9 s apart to stay inside the token budget (see §5.2).

**Provider and model are auditable:** echoed in every API response (`provider` block), the header status pill, `/api/health`, and `reports/evaluation.json` (`provider`). The submitted report records `{"provider": "groq", "model": "openai/gpt-oss-120b", "label": "Groq · openai/gpt-oss-120b"}`.

---

## 5. Evaluation design

`scripts/evaluate.py` produces `reports/evaluation.json` in two phases.

### 5.1 Retrieval ablation (no generation, provider-independent)

For each of the 11 answerable questions and each variant, retrieve passages and compute:

- **Fact recall** — share of required fact groups whose regex matches at least one retrieved passage.
- **Full fact recall** — 1 only if every required fact group is found in the retrieved context.
- **Gold-doc hit** — share of gold documents represented among retrieved passages.
- **All gold docs** — 1 if every gold document is represented.
- **MRR** — reciprocal rank of the first passage that comes from a gold document *and* contains at least one required fact.

This runs no LLM and isolates retrieval quality from generation behaviour; its numbers are identical regardless of the generation provider. (The cross-encoder for `hybrid_rerank` is the only extra model, loaded only by the script when the rerank variant is not skipped.)

### 5.2 Answer comparison

Each of the 15 questions is answered in baseline and improved mode with the same provider, model and temperature (`temperature=0`). For Groq the model is `openai/gpt-oss-120b` with `reasoning_effort=low` and `max_tokens = 140 + 600`. Free-tier pacing: the script sleeps **9 s before each call after the first** when the provider is Groq (default pace 9.0 s for Groq, 0 otherwise; override with `--pace`). The sleep happens **outside** the timed pipeline call, is recorded as `settings.pace_seconds`, and only affects total runtime. Latency in the report is pipeline wall-clock (retrieval + one hosted API call).

The final answer (after the guardrail in improved mode) is scored by `sootra/evaluation.py::score_answer`:

- **Answerable (11):** PASS = not refused **and** every `must_include` regex group matches **and** no `must_exclude` pattern matches **and** at least one citation **and** every cited passage's document is in `gold_docs`.
- **Unanswerable (4):** PASS = refused **and** zero citations.

Additional metrics: fact coverage (macro mean of per-question fact-group ratios), full fact coverage, cite-gold rate (answerable answers with ≥ 1 citation in gold docs), citation precision (per-question share of cited passages whose document is gold, 0 when uncited; averaged over the 11 answerable questions), gold-doc recall, grounded answer rate, abstention rate, citations per answer, mean/median latency, mean retrieval and LLM time. Each result entry stores the question metadata, score, final answer, raw draft, and the complete response (citations, retrieved passages, guardrail trace, timings, raw draft), so the UI and the written review can inspect everything.

`reports/evaluation.json` is rewritten incrementally during the run, and a completed report can be re-scored without calling the model again via `py scripts/rescore.py --write --note "…"`. The rescore appends a `rescoring` block with timestamp, note and the list of changed fields; the original `generated_utc`, answers and timings are untouched.

---

## 6. API contract

| Method | Path | Response |
|---|---|---|
| `GET` | `/` | `web/index.html` |
| `GET` | `/static/*` | SPA assets (CSS, JS, fonts, favicon) |
| `GET` | `/api/health` | `status` (`ok` or `degraded` when the LLM key is missing), corpus counts, indexed passages per mode, embedding model/dim, active LLM provider block (`llm`), mode descriptions and prompts, retrieval constants, guardrail thresholds, refusal text |
| `GET` | `/api/samples` | Six sample questions flagged in `questions.json` (id, category, label, question) |
| `GET` | `/api/documents` | Manifest documents with page count, format, bytes, chunk count per mode, section count, plus the corpus disclaimer |
| `GET` | `/api/evaluation` | Full `reports/evaluation.json` (404 with a hint if absent) |
| `GET` | `/api/evaluation/file` | The same report as a downloadable JSON file (`sootra_evaluation.json`) |
| `POST` | `/api/chat` | Body `{question: 1..500 chars, mode: "baseline" \| "improved"}`. Returns the answer, citations, retrieved passages with scores, guardrail trace, timings, provider and top-k |
| `GET` | `/docs` | Interactive OpenAPI documentation generated by FastAPI |

Chat response shape (abridged from a real improved run):

```json
{
  "mode": "improved",
  "variant": "hybrid_structured",
  "question": "Why are defects longer than nine inches penalised in the four-point system, and when is a roll rejected?",
  "answer": "Defects over 9 inches score 4 points, and a roll is rejected if the average for the roll exceeds 20 points per 100 square yards. Source: [S1]",
  "refused": false,
  "refusal_trigger": null,
  "refusal_reason": null,
  "citations": [
    {"citation_number": 1, "doc_id": "quality_inspection", "doc_title": "Quality Inspection and Defect Classification", "section_path": "2. Fabric inspection › 2.1 The four-point system", "page": 1, "text": "...", "dense_score": 0.71, "bm25_score": 12.4, "rrf_score": 0.032, "rerank_score": null}
  ],
  "retrieved": [ "...all top-k passages, citation_number set when cited..." ],
  "raw_answer": "...the draft as returned by the hosted model...",
  "provider": {"provider": "groq", "model": "openai/gpt-oss-120b", "label": "Groq · openai/gpt-oss-120b"},
  "timings_ms": {"retrieval": 26.0, "llm": 1100.0, "total": 1126.0},
  "guardrail": {"checked": true, "valid_citations": [1], "dropped_citations": [], "attribution": "explicit", "sentences": []},
  "top_k": 6
}
```

Errors: **400** for blank/whitespace questions (after collapse) or a rejected mode/variant from the pipeline, **422** for schema violations (missing question, > 500 characters, unknown mode), **503** if no LLM provider is configured (with the key setup message), **502** if the LLM provider fails (including exhausted retries), **500** for unexpected failures. The SPA renders error cards with a retry button. The live check script observed 400/422/200 paths on the Groq-backed server — see `reports/api_checks.json`.

---

## 7. Frontend architecture

`web/` is a static single-page app with no framework and no build step:

- **Views** — `Chat`, `Evaluation`, `Method`, switched by buttons and `location.hash` (`#chat`, `#evaluation`, `#method`).
- **Chat view**
  - Mode switch (Improved / Baseline) and a short note describing the active pipeline.
  - Welcome card with corpus stats, a hosted-model description, and six sample questions grouped as single-source, multi-source, and not-in-documents.
  - Conversation: user bubbles; assistant cards containing inline `[S#]` citation chips, source cards (document title, filename, page, section path, passage text, dense/BM25/RRF chips), and a collapsible “Retrieved passages” panel with all top-k passages, the guardrail trace (per-sentence support and chosen labels), raw draft when it differs, and timings.
  - Refusal panel with the canonical insufficiency message, the trigger, and the guardrail outcome. An info banner explains when labels were added by the attribution fallback (not shown in the Groq run, because none needed it).
  - Sticky composer (Enter to send, Shift+Enter for a newline, 500-character counter, auto-growing textarea). While waiting, a loading card shows elapsed seconds and a hint that the hosted model usually answers in a second or two; on phones the placeholder shortens to “Ask the handbook…”.
  - New-conversation button resets the thread.
- **Evaluation view** (reads `/api/evaluation`) — KPI cards (baseline → improved), metric comparison bars, the retrieval ablation table, the 15 question-by-question expandable rows showing both answers and all scoring fields, scoring rules, and (when present) a “Scoring re-scored after run” chip with the rescoring timestamp and note in the completion banner.
- **Method view** — indexed architecture flowchart (Groq step labelled `Groq · gpt-oss-120b`), technology choices, improvement cards whose “Measured” evidence is filled from the report at load time, limitations rewritten for the Groq results, run/config commands and environment variables.
- **Accessibility & robustness** — all model/document text is escaped before insertion; buttons have accessible names; focus-visible outlines; `aria-live` conversation; `prefers-reduced-motion`; responsive breakpoints at 1120/960/760/460 px; mobile shows a single column with the aside below the chat.
- **Fonts** — Fraunces (serif display) and Manrope (UI sans) are bundled locally as woff2, copied from the Project 1 workspace; no network requests are needed at runtime.

---

## 8. Design decisions and trade-offs

| Decision | Rationale | Trade-off accepted |
|---|---|---|
| Hosted Groq API as the default generator (`openai/gpt-oss-120b`, free tier) | No local generative model to install, load or wait for; strong instruction following and factual recall (improved pass rate 14/15; baseline 6/15); ~1–2 s per answer; provider recorded in every response | Requires a key and network; free-tier limits observed at 100 requests/day and 8,000 tokens/minute per model, so evaluation paces requests; provider lineup/limits can change (model configurable; Gemini/OpenAI alternatives built in); no offline generation fallback |
| Local MiniLM embedder via `transformers` | Groq has no embeddings endpoint; the committed FAISS indexes are MiniLM vectors; 384-d CPU embeddings take ~25–30 ms per query and need no key | One small model download (≈ 90 MB) on first use; a different embedder requires re-indexing; one less heavy dependency than `sentence-transformers` (identical weights/pooling/normalisation, covered by tests) |
| No local LLM fallback | The brief allows hosted models and the project goal is a lightweight demo; a tiny local model was measured slower (~20–50 s/answer) and weaker; keeping a second generation path would add weight without being used | Chat does not work offline; without a key the server starts in degraded state and `/api/chat` returns 503 with setup instructions |
| Exact FAISS `IndexFlatIP` | Corpus is tiny (≤ 105 passages); exact search removes approximate-recall noise from the evaluation | Does not demonstrate ANN indexing; at ≥ 10⁵ passages an IVF/HNSW index would be needed (FAISS scales) |
| Section-aware passages ~80 words | Matches the handbook's heading structure and the granularity of exam-style questions | Extra chunks (105 vs 61) and a different top-k than baseline; top-k is adjusted for equal context budget |
| BM25 in-house | ~70 lines, no extra package, Unicode-safe for ISO marks and units, transparent tokenisation | No stemming/lemmatisation; plural/singular mismatches rely on the dense half of hybrid retrieval |
| RRF instead of score blending | Cosine similarity and BM25 scores are not comparable; RRF is parameter-light | Discards score magnitude; relies on candidate depth (12 each) |
| No reranker in production | Ablation showed cross-encoder gains in MRR (0.939 → 0.955) but a drop in full-fact recall (90.9% → 81.8%) on multi-part questions | Some single-fact ranking quality is left unused; kept available as an ablation variant |
| Concise prompt with one worked example | `Source: [S#]` example anchors ASCII citation formatting for gpt-oss-120b; improved run had 100% answerable answers with explicit valid labels vs baseline's full-width citations; still concise for a reasoning model | The baseline prompt's bare rule is not enough for this model; prompt was not re-tuned specifically on Groq beyond this |
| Deterministic lexical attribution fallback | Fail-closed, explainable, no extra model; turns uncited drafts into cited ones or refusals (unit-tested safety net; unused in the Groq run) | Paraphrase-heavy valid answers can be refused; copied-but-irrelevant sentences can pass; does not verify numbers |
| Synchronous single-flight chat endpoint | Simple; serialises requests to stay inside free-tier rate limits | One slow request blocks other chat requests; other endpoints stay responsive |
| Retry with backoff + pacing in the evaluator | Free-tier 429s are transient; retry honours `Retry-After`; evaluator paces 9 s to avoid token-per-minute bursts; pacing excluded from latency | A full evaluation takes ~5–6 min; pacing is a client-side choice recorded in `settings.pace_seconds`, not a provider requirement for every account |
| Client-side rendered Evaluation/Method data | No templating dependency; report JSON is the single source of truth | A little more JavaScript; a marked-rendering dependency is not needed |
| Demo corpus written in-house | Full control over facts, section structure, and deliberately unanswerable questions; avoids licensing issues | Illustrative content, not authoritative standards; clearly disclaimed |
| Single-turn chat | The brief asks for a RAG chatbot with source display; multi-turn memory adds retrieval-query rewriting complexity | Follow-up questions need to be self-contained |

---

## 9. Reproducibility

- **Determinism:** embeddings are deterministic; all three provider clients send `temperature=0`. Groq's `gpt-oss-120b` with `reasoning_effort=low` is close to deterministic in practice, but as a hosted model it can vary slightly across runs or provider-side updates — the report records the exact provider and model, and the answers are saved for inspection. Latency varies with network and provider load.
- **Models:** MiniLM (≈ 90 MB) is downloaded once from Hugging Face and cached by `transformers`; the ms-marco cross-encoder is downloaded only if the rerank ablation is run. **No generative model weights are downloaded.** Generation requires network access and `GROQ_API_KEY` (or one of the optional provider keys).
- **Knowledge base:** `py scripts/build_kb.py` is deterministic (fixed document text); PDF timestamps are the only variable bytes, so file SHA-256 values in `manifest.json` change when regenerated. The committed corpus and indexes are the ones the report and screenshots used (baseline 61 chunks, improved 105 chunks, dim 384).
- **Report contents:** `reports/evaluation.json` records `provider`, `settings` (models, top-k values, prompts, thresholds, `pace_seconds`), `generated_utc`, `runtime_seconds`, per-question retrieved chunk IDs, raw drafts, final answers, guardrail traces, scores, timings, the 4-variant ablation, and any post-run `rescoring` block (timestamp, note, field-level changes). The submitted report was generated `2026-12-26T06:41:35Z` (317.5 s) and re-scored `2026-12-26T06:45:02Z`.
- **Free-tier pacing:** 9 s between answers, outside the timed call, 30 answers for a full `--mode both` run (≈ 27K answer tokens of context+prompt+completion in total at ~900 tokens each). Live API checks use 3 answers and screenshot capture uses 4. If a 429 still occurs, the client retries automatically and logs it.
- **Re-score without re-running:** refining `evaluation/questions.json` patterns can be applied to the saved answers with `py scripts/rescore.py --write --note "…"`; no model calls are made and the diff is appended under `rescoring`.
- **Commands:** `py scripts/evaluate.py --no-llm` (retrieval only, ≈ 30 s), `py scripts/evaluate.py --mode both` (full run, ≈ 5–6 min with Groq), `py scripts/check_api.py` (3 live turns), `py scripts/capture_screenshots.py` (4 live turns), `py -m pytest -q tests/test_core.py` (no network). An environment variable `SOOTRA_LOG_RATE_LIMIT=1` logs Groq's remaining quota from response headers while running the server or evaluation.
