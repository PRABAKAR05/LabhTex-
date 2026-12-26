/* Sootra · single-page front end (no framework, no build step). */
(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const state = {
    health: null,
    samples: [],
    docs: [],
    mode: "improved",
    busy: false,
    msgSeq: 0,
    messagesCount: 0,
    view: "chat",
    evaluation: null,
    retry: new Map(),
  };

  let evaluationPromise = null;
  const reduceMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const MODE_NOTES = {
    improved:
      "Section passages · FAISS + BM25 (RRF, top-6) · example-driven prompt · citation guardrail",
    baseline:
      "Baseline: fixed 700-character chunks · dense top-4 · raw model answer, no citation guardrail",
  };
  const COMPOSER_HINTS = {
    improved: "Enter to send · Shift+Enter for a new line · each question is answered independently",
    baseline: "Baseline mode — the raw model answer is shown as-is; citations and refusals may be missing",
  };
  const CATEGORY_LABELS = {
    single_source: "Single source",
    multi_source: "Multi-source",
    unanswerable: "Unanswerable",
  };
  const ATTRIBUTION_LABELS = {
    explicit: "explicit labels validated",
    auto: "auto-attribution fallback",
    model_refusal: "model refusal detected",
    attempted_failed: "attribution failed → refusal",
    no_content: "draft had no content",
    none: "not applied (baseline)",
  };
  const REFUSAL_TRIGGERS = {
    llm_refusal: "model refusal",
    unsupported_answer: "attribution check failed",
    empty_answer: "empty draft",
    no_content: "no substantive answer",
    no_passages: "no passages retrieved",
  };
  const VARIANT_LABELS = {
    dense_fixed: "Dense · fixed chunks",
    dense_structured: "Dense · section chunks",
    hybrid_structured: "Hybrid RRF · section chunks",
    hybrid_rerank: "Hybrid RRF + reranker",
  };

  // ------------------------------------------------------------------ helpers
  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function plural(count, singular, pluralForm) {
    return `${count} ${count === 1 ? singular : pluralForm || `${singular}s`}`;
  }

  function fmtNum(value, digits) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return null;
    return Number(value).toFixed(digits);
  }

  function fmtMs(ms) {
    if (ms === null || ms === undefined) return "—";
    if (ms < 1000) return `${Math.round(ms)} ms`;
    return `${(ms / 1000).toFixed(1)} s`;
  }

  function fmtRatio(value) {
    if (value === null || value === undefined) return "—";
    return `${(Math.round(value * 1000) / 10).toFixed(1)}%`;
  }

  function fmtSeconds(ms) {
    if (ms === null || ms === undefined) return "—";
    return `${(ms / 1000).toFixed(1)} s`;
  }

  function clampPct(fraction) {
    const value = Math.max(0, Math.min(1, Number(fraction) || 0));
    return (value * 100).toFixed(1);
  }

  function citeLabel(number, mode) {
    return mode === "improved" ? `S${number}` : `${number}`;
  }

  function attributionLabel(value) {
    return ATTRIBUTION_LABELS[value] || value || "not applied";
  }

  function icon(name, size = 16) {
    const common = `width="${size}" height="${size}" viewBox="0 0 20 20" fill="none" aria-hidden="true"`;
    if (name === "book") {
      return `<svg ${common}><path d="M3.5 4.5c2.2-.6 4.2-.4 6.5.9 2.3-1.3 4.3-1.5 6.5-.9v10.2c-2.2-.6-4.2-.4-6.5.9-2.3-1.3-4.3-1.5-6.5-.9V4.5Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M10 5.4v10.2" stroke="currentColor" stroke-width="1.5"/></svg>`;
    }
    if (name === "slash") {
      return `<svg ${common}><circle cx="10" cy="10" r="6.5" stroke="currentColor" stroke-width="1.5"/><path d="M5.6 14.4 14.4 5.6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>`;
    }
    if (name === "shield") {
      return `<svg ${common} width="${size}" height="${size}"><path d="M10 2.8 16 5v4.6c0 3.6-2.4 6.2-6 7.6-3.6-1.4-6-4-6-7.6V5l6-2.2Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M7.2 10.1 9.2 12l3.6-3.9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    }
    if (name === "info") {
      return `<svg ${common}><circle cx="10" cy="10" r="7" stroke="currentColor" stroke-width="1.5"/><path d="M10 9v4.2M10 6.4v.3" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>`;
    }
    if (name === "spark") {
      return `<svg ${common}><path d="M10 2.6 11.7 7.6 16.8 9.2 11.7 10.9 10 16 8.3 10.9 3.2 9.2 8.3 7.6 10 2.6Z" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>`;
    }
    if (name === "chevron") {
      return `<svg ${common} width="${size}" height="${size}"><path d="M5.5 8 10 12.4 14.5 8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    }
    return "";
  }

  function markSvg(size = 18) {
    return `<svg viewBox="0 0 40 40" width="${size}" height="${size}" aria-hidden="true"><path d="M10.5 14.5c4.2-3.2 14.8-3.2 19 0M10.5 20c4.2-3.2 14.8-3.2 19 0M10.5 25.5c4.2-3.2 14.8-3.2 19 0" stroke="#f4f0e6" stroke-width="2.4" fill="none" stroke-linecap="round"/><path d="M20 8.5v23" stroke="#e7a33c" stroke-width="2.6" stroke-linecap="round"/></svg>`;
  }

  async function api(path, options = {}) {
    const init = { method: options.method || "GET", headers: { ...(options.headers || {}) } };
    if (options.body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = options.body;
    }
    const res = await fetch(path, init);
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const data = await res.json();
        if (data && data.detail) {
          detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        }
      } catch (err) {
        /* keep the status message */
      }
      throw new Error(detail);
    }
    return res.json();
  }

  let toastTimer = null;
  function toast(message) {
    const el = $("#toast");
    if (!el) return;
    el.textContent = message;
    el.classList.add("is-visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("is-visible"), 3600);
  }

  function scrollToElement(el, block = "start") {
    if (!el) return;
    el.scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block });
  }

  function scoreChips(item) {
    const chips = [];
    if (item.dense_score !== null && item.dense_score !== undefined) {
      chips.push(`<span class="score-chip">dense ${fmtNum(item.dense_score, 3)}</span>`);
    }
    if (item.bm25_score !== null && item.bm25_score !== undefined) {
      chips.push(`<span class="score-chip">bm25 ${fmtNum(item.bm25_score, 2)}</span>`);
    }
    if (item.rrf_score !== null && item.rrf_score !== undefined) {
      chips.push(`<span class="score-chip">rrf ${fmtNum(item.rrf_score, 4)}</span>`);
    }
    if (item.rerank_score !== null && item.rerank_score !== undefined) {
      chips.push(`<span class="score-chip">rerank ${fmtNum(item.rerank_score, 2)}</span>`);
    }
    return chips.join("");
  }

  // ------------------------------------------------------------------- views
  function showView(view, updateHash = true) {
    if (!["chat", "evaluation", "method"].includes(view)) view = "chat";
    state.view = view;
    $$(".view").forEach((panel) => {
      panel.classList.toggle("is-active", panel.dataset.viewPanel === view);
    });
    $$(".nav-link").forEach((btn) => {
      const active = btn.dataset.view === view;
      btn.classList.toggle("is-active", active);
      if (active) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
    if (updateHash && location.hash !== `#${view}`) {
      history.replaceState(null, "", `#${view}`);
    }
    if (view === "evaluation") loadEvaluationView();
    window.scrollTo({ top: 0, behavior: reduceMotion() ? "auto" : "smooth" });
  }

  // ------------------------------------------------------------------ health
  function applyHealth() {
    const health = state.health;
    if (!health) return;
    const dot = $("#status-dot");
    const label = $("#header-provider");
    const status = $("#header-status");
    if (dot) dot.classList.add("is-ready");
    if (label) label.textContent = health.llm.label || health.llm.model || "Model ready";
    if (status) {
      status.title = `Provider: ${health.llm.provider} · ${health.llm.model} · Embedding: ${health.embedding_model}`;
    }
  }

  function setHealthError(message) {
    const dot = $("#status-dot");
    const label = $("#header-provider");
    if (dot) dot.classList.add("is-error");
    if (label) label.textContent = "Backend unavailable";
    toast(message || "Could not reach the Sootra backend.");
  }

  function renderDocs() {
    const docs = state.docs;
    const list = $("#doc-list");
    const h = state.health;
    if (!list) return;
    const docCount = $("#kb-doc-count");
    if (docCount) docCount.textContent = `${docs.length} docs`;
    const summary = $("#kb-summary");
    if (summary && h) {
      summary.textContent = `${h.corpus.pdf_documents} PDF · ${h.corpus.txt_documents} TXT · ${h.indexed.improved} passages in improved mode`;
    }
    list.innerHTML = docs
      .map((doc) => {
        const meta = [
          String(doc.format || "").toUpperCase(),
          `${doc.pages} ${doc.pages === 1 ? "page" : "pages"}`,
          plural(doc.chunks_improved || 0, "passage"),
        ].join(" · ");
        return `<li class="doc-item" title="${escapeHtml(doc.subtitle || doc.title)}">
          <span class="doc-num">${String(doc.number).padStart(2, "0")}</span>
          <div>
            <p class="doc-title">${escapeHtml(doc.title)}</p>
            <p class="doc-meta">${escapeHtml(meta)}</p>
          </div>
        </li>`;
      })
      .join("");
  }

  // ----------------------------------------------------------------- welcome
  function renderWelcome() {
    const conv = $("#conversation");
    if (!conv) return;
    const h = state.health;
    const samples = state.samples || [];
    const groups = [
      { tone: "single", title: "Answerable from one document", items: samples.filter((s) => s.category === "single_source") },
      { tone: "multi", title: "Needs several documents or sections", items: samples.filter((s) => s.category === "multi_source") },
      { tone: "none", title: "Not in the handbook — should be refused", items: samples.filter((s) => s.category === "unanswerable") },
    ];
    const sampleGroups = groups
      .filter((g) => g.items.length)
      .map((g) => {
        const chips = g.items
          .map((s) => {
            const ic = g.tone === "none" ? icon("slash", 15) : icon("book", 15);
            return `<button type="button" class="sample-chip ${g.tone === "none" ? "is-refusal" : ""}" data-sample-id="${escapeHtml(s.id)}" title="${escapeHtml(s.question)}">${ic}<span>${escapeHtml(s.label)}</span></button>`;
          })
          .join("");
        return `<div class="sample-group" data-tone="${g.tone}">
          <p class="group-head"><span class="group-dot"></span>${escapeHtml(g.title)}</p>
          <div class="sample-list">${chips}</div>
        </div>`;
      })
      .join("");

    const stats = [
      { value: h ? String(h.corpus.documents) : "9", label: "Documents" },
      { value: h ? String(h.indexed.improved) : "105", label: "Section passages" },
      { value: h && h.dim ? `${h.dim}-d` : "384-d", label: "MiniLM embeddings" },
      { value: "2", label: "Pipelines compared" },
    ]
      .map((s) => `<div class="stat"><span class="stat-value">${escapeHtml(s.value)}</span><span class="stat-label">${escapeHtml(s.label)}</span></div>`)
      .join("");

    conv.innerHTML = `<section class="welcome-card" aria-label="Welcome">
      <p class="eyebrow">${h ? "RAG over a textile handbook" : "Loading knowledge base…"}</p>
      <h1 class="welcome-title">Ask the handbook.<br><em>See exactly where the answer came from.</em></h1>
      <p class="welcome-lede">Sootra searches nine reference documents with embeddings and keyword matching, asks a hosted language model to answer <strong>only</strong> from the retrieved passages, and labels every claim with its source. When the handbook cannot answer, it says so.</p>
      <div class="welcome-stats">${stats}</div>
      ${sampleGroups ? `<div class="sample-groups">${sampleGroups}</div>` : ""}
    </section>`;
  }

  function disableSamples(disabled) {
    $$(".sample-chip").forEach((btn) => {
      btn.disabled = disabled;
    });
  }

  // ------------------------------------------------------------------- modes
  function setMode(mode) {
    if (!["improved", "baseline"].includes(mode)) return;
    state.mode = mode;
    $$(".mode-btn").forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    updateModeUI();
  }

  function updateModeUI() {
    const note = $("#mode-note");
    if (note) note.textContent = MODE_NOTES[state.mode];
    const hint = $("#composer-hint");
    if (hint) hint.textContent = COMPOSER_HINTS[state.mode];
    const input = $("#question-input");
    if (input) {
      // A textarea placeholder wraps but a one-line textarea cannot show the second
      // line, so phones get a short prompt that fits next to the Ask button.
      const compact = window.matchMedia && window.matchMedia("(max-width: 560px)").matches;
      input.placeholder = compact
        ? "Ask the handbook…"
        : state.mode === "improved"
          ? "Ask the handbook — e.g. What insurance cover does CIF require?"
          : "Ask in baseline mode — e.g. How should a wool sweater be washed?";
    }
  }

  // ---------------------------------------------------------------- messages
  function markHead(mode, extra = "") {
    const label = mode === "improved" ? "Improved" : "Baseline";
    return `<header class="msg-head">
      <span class="assistant-mark" aria-hidden="true">${markSvg(18)}</span>
      <span class="msg-author">Sootra</span>
      <span class="msg-mode-badge is-${mode}">${label}</span>
      ${extra}
    </header>`;
  }

  function loadingMarkup(mode) {
    return `${markHead(mode)}
      <div class="msg-content">
        <div class="loader">
          <span class="loader-dots" aria-hidden="true"><span></span><span></span><span></span></span>
          <span class="loader-text">Searching the passages and drafting an answer…</span>
          <span class="loader-elapsed">0 s</span>
        </div>
      </div>`;
  }

  function errorMarkup(message, msgId, mode) {
    return `${markHead(mode)}
      <div class="msg-content">
        <div class="msg-error-content">
          <p class="error-title">The answer could not be generated.</p>
          <p class="error-detail">${escapeHtml(message)}</p>
          <button type="button" class="retry-btn" data-retry="${escapeHtml(msgId)}">Try again</button>
        </div>
      </div>`;
  }

  function renderAnswer(text, citedRanks, mode) {
    const lines = String(text || "")
      .split(/\n+/)
      .map((line) => line.trim())
      .filter(Boolean);
    const html = lines
      .map((line) => {
        let safe = escapeHtml(line);
        safe = safe.replace(/\[\s*S?(\d{1,2})\s*\]/gi, (match, numStr) => {
          const n = Number(numStr);
          if (!citedRanks.has(n)) return match;
          return `<button type="button" class="cite-chip" data-cite="${n}" aria-label="Jump to source ${citeLabel(n, mode)}">[${citeLabel(n, mode)}]</button>`;
        });
        return `<p>${safe}</p>`;
      })
      .join("");
    return html || "<p></p>";
  }

  function sourceCardMarkup(src, mode, msgId) {
    const section = src.section_path || src.section || "";
    const page = src.page ? ` · page ${src.page}` : "";
    return `<article class="source-card" id="src-${msgId}-${src.citation_number}" data-source="${src.citation_number}">
      <div class="source-head">
        <span class="source-label">[${citeLabel(src.citation_number, mode)}]</span>
        <div class="source-title-wrap">
          <h4 class="source-title">${escapeHtml(src.doc_title)}</h4>
          <p class="source-sub">${escapeHtml(src.doc_filename)}${escapeHtml(page)}</p>
        </div>
      </div>
      ${section ? `<p class="source-section">${escapeHtml(section)}</p>` : ""}
      <p class="source-text">${escapeHtml(src.text)}</p>
      <div class="score-row">${scoreChips(src)}</div>
    </article>`;
  }

  function sourcesMarkup(citations, mode, msgId) {
    const cards = citations.map((src) => sourceCardMarkup(src, mode, msgId)).join("");
    return `<section class="sources-block" aria-label="Sources for this answer">
      <h3 class="sources-title">Sources <span>${plural(citations.length, "cited passage")}</span></h3>
      <div class="source-cards">${cards}</div>
    </section>`;
  }

  function refusalMarkup(res, guardrail) {
    const improved = res.mode === "improved";
    const trigger = res.refusal_trigger || "";
    const triggerLabel = REFUSAL_TRIGGERS[trigger] || trigger;
    const chips = [];
    if (triggerLabel) chips.push(`<span class="refusal-chip">Trigger · ${escapeHtml(triggerLabel)}</span>`);
    if (res.mode === "improved" && guardrail && guardrail.attribution) {
      chips.push(`<span class="refusal-chip">Guardrail · ${escapeHtml(attributionLabel(guardrail.attribution))}</span>`);
    }
    chips.push(`<span class="refusal-chip">Citations · none returned</span>`);
    return `<div class="refusal-panel" role="note">
      <span class="refusal-label">${icon("shield", 14)} ${improved ? "Insufficient information" : "Model declined"}</span>
      <p class="refusal-text">${escapeHtml(res.answer)}</p>
      ${res.refusal_reason ? `<p class="refusal-reason">${escapeHtml(res.refusal_reason)}</p>` : ""}
      <div class="refusal-chips">${chips.join("")}</div>
    </div>`;
  }

  function attributionNoteMarkup() {
    return `<div class="attribution-note">${icon("info", 15)}<span><strong>Source labels added by the attribution check.</strong> The model draft came back without labels, so every factual sentence was matched against the retrieved passages by content-word overlap and the strongest match was appended.</span></div>`;
  }

  function retrievedItemMarkup(p, mode) {
    const cited = p.citation_number !== null && p.citation_number !== undefined;
    const loc = [p.section_path || p.section, p.page ? `p. ${p.page}` : ""].filter(Boolean).join(" · ");
    return `<li class="retrieved-item ${cited ? "is-cited" : ""}">
      <div class="retrieved-head">
        <span class="rank-badge">#${p.rank}</span>
        <span class="retrieved-title">${escapeHtml(p.doc_title)}</span>
        ${loc ? `<span class="retrieved-loc">${escapeHtml(loc)}</span>` : ""}
        ${cited ? `<span class="cited-flag">Cited [${citeLabel(p.citation_number, mode)}]</span>` : ""}
      </div>
      <p class="retrieved-text">${escapeHtml(p.text)}</p>
      <div class="score-row">${scoreChips(p)}</div>
    </li>`;
  }

  function retrievalDetailsMarkup(res) {
    const guardrail = res.guardrail || {};
    const retrieved = res.retrieved || [];
    const tags = [];
    tags.push(`<span class="meta-tag">${escapeHtml(VARIANT_LABELS[res.variant] || res.variant || "retrieval")}</span>`);
    tags.push(`<span class="meta-tag">top-${escapeHtml(String(res.top_k))}</span>`);
    if (res.mode === "improved") {
      tags.push(
        `<span class="meta-tag ${guardrail.checked ? "is-green" : ""}">guardrail · ${escapeHtml(attributionLabel(guardrail.attribution))}</span>`
      );
    } else {
      tags.push(`<span class="meta-tag is-saffron">guardrail · off</span>`);
    }
    if (res.timings_ms) {
      tags.push(`<span class="meta-tag">retrieval ${escapeHtml(fmtMs(res.timings_ms.retrieval))}</span>`);
      tags.push(`<span class="meta-tag">model ${escapeHtml(fmtMs(res.timings_ms.llm))}</span>`);
    }
    if (res.provider && res.provider.label) {
      tags.push(`<span class="meta-tag">${escapeHtml(res.provider.label)}</span>`);
    }

    const sentences = guardrail.sentences || [];
    const attrRows = sentences
      .map((s) => {
        const verdict = s.supported
          ? (s.chosen || []).map((n) => `[${citeLabel(n, res.mode)}]`).join(" ")
          : "not supported";
        const coverage = typeof s.best_coverage === "number" ? s.best_coverage.toFixed(2) : "—";
        return `<tr><td>${coverage}</td><td>${escapeHtml(s.sentence)}</td><td>${escapeHtml(verdict)}</td></tr>`;
      })
      .join("");
    const attrTable = attrRows
      ? `<table class="attr-table">
          <thead><tr><th>Support</th><th>Draft sentence</th><th>Passage(s)</th></tr></thead>
          <tbody>${attrRows}</tbody>
        </table>`
      : "";

    const rawDraft =
      res.raw_answer && res.raw_answer.trim() && res.raw_answer.trim() !== String(res.answer || "").trim()
        ? `<div class="raw-draft-label">Raw model draft</div><pre class="raw-draft">${escapeHtml(res.raw_answer)}</pre>`
        : "";

    const list = retrieved.map((p) => retrievedItemMarkup(p, res.mode)).join("");
    return `<details class="retrieval-details">
      <summary>Retrieved passages (${retrieved.length}) · how this answer was found</summary>
      <div class="retrieval-body">
        <div class="retrieval-meta">${tags.join("")}</div>
        ${attrTable}
        <ol class="retrieved-list">${list}</ol>
        ${rawDraft}
      </div>
    </details>`;
  }

  function assistantMarkup(res, msgId) {
    const mode = res.mode === "baseline" ? "baseline" : "improved";
    const guardrail = res.guardrail || {};
    const citations = res.citations || [];
    const citedRanks = new Set(citations.map((c) => c.citation_number));
    const timings = res.timings_ms || {};
    const totalText = timings.total !== undefined ? fmtMs(timings.total) : "";
    const totalTitle = timings.total !== undefined
      ? `Retrieval ${fmtMs(timings.retrieval)} · generation ${fmtMs(timings.llm)} · total ${fmtMs(timings.total)}`
      : "";

    let body = "";
    if (res.refused) {
      body += refusalMarkup(res, guardrail);
    } else {
      body += `<div class="answer-text">${renderAnswer(res.answer, citedRanks, mode)}</div>`;
      if (mode === "improved" && guardrail.attribution === "auto") {
        body += attributionNoteMarkup();
      }
      if (citations.length) {
        body += sourcesMarkup(citations, mode, msgId);
      }
    }
    const timing = totalText
      ? `<span class="msg-timing" title="${escapeHtml(totalTitle)}">${escapeHtml(totalText)}</span>`
      : "";
    return `${markHead(mode, timing)}<div class="msg-content">${body}</div>${retrievalDetailsMarkup(res)}`;
  }

  // ------------------------------------------------------------------ sending
  function appendUserMessage(question) {
    const conv = $("#conversation");
    const welcome = $(".welcome-card", conv);
    if (welcome) conv.innerHTML = "";
    state.messagesCount += 1;
    conv.insertAdjacentHTML(
      "beforeend",
      `<article class="msg msg-user">
        <span class="msg-meta">You</span>
        <div class="msg-body"><p>${escapeHtml(question)}</p></div>
      </article>`
    );
  }

  function setBusy(busy) {
    state.busy = busy;
    const send = $("#send-btn");
    if (send) send.disabled = busy;
    disableSamples(busy);
  }

  async function runAssistant(question, mode) {
    setBusy(true);
    const conv = $("#conversation");
    const msgId = `m${++state.msgSeq}`;
    const article = document.createElement("article");
    article.className = "msg msg-assistant is-loading";
    article.id = msgId;
    article.dataset.mode = mode;
    article.innerHTML = loadingMarkup(mode);
    conv.appendChild(article);
    const lastUser = conv.querySelector(".msg-user:last-of-type");
    scrollToElement(lastUser || article, "start");

    const started = performance.now();
    const elapsedEl = $(".loader-elapsed", article);
    const textEl = $(".loader-text", article);
    const timer = setInterval(() => {
      const secs = Math.round((performance.now() - started) / 1000);
      if (elapsedEl) elapsedEl.textContent = `${secs} s`;
      if (textEl && secs >= 9) {
        textEl.textContent = "Still drafting — the hosted model usually answers in a second or two, occasionally longer.";
      }
    }, 1000);

    try {
      const res = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({ question, mode }),
      });
      article.classList.remove("is-loading");
      article.innerHTML = assistantMarkup(res, msgId);
    } catch (err) {
      article.classList.remove("is-loading");
      article.classList.add("is-error");
      state.retry.set(msgId, { question, mode });
      article.innerHTML = errorMarkup(err.message || "Unexpected error.", msgId, mode);
    } finally {
      clearInterval(timer);
      setBusy(false);
    }
  }

  async function sendQuestion(raw) {
    const question = String(raw || "").replace(/\s+/g, " ").trim();
    if (!question || state.busy) return;
    if (question.length > 500) {
      toast("Questions are limited to 500 characters.");
      return;
    }
    const mode = state.mode;
    const input = $("#question-input");
    appendUserMessage(question);
    if (input) {
      input.value = "";
      autoGrow();
      updateCharCount();
    }
    await runAssistant(question, mode);
  }

  function newConversation() {
    if (state.busy) {
      toast("Wait for the current answer to finish before starting again.");
      return;
    }
    state.messagesCount = 0;
    state.retry.clear();
    renderWelcome();
    const input = $("#question-input");
    if (input) input.focus();
    window.scrollTo({ top: 0, behavior: reduceMotion() ? "auto" : "smooth" });
  }

  function autoGrow() {
    const el = $("#question-input");
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }

  function updateCharCount() {
    const el = $("#question-input");
    const counter = $("#char-count");
    if (!el || !counter) return;
    const len = el.value.length;
    counter.textContent = `${len} / 500`;
    counter.hidden = len === 0;
  }

  // -------------------------------------------------------------- evaluation
  function loadEvaluationView() {
    const container = $("#evaluation-content");
    if (!container) return;
    if (state.evaluation) {
      renderEvaluation(state.evaluation);
      return;
    }
    container.innerHTML = `<div class="loading-block">Loading evaluation report…</div>`;
    ensureEvaluation()
      .then((report) => {
        if (state.view === "evaluation") renderEvaluation(report);
      })
      .catch((err) => {
        container.innerHTML = `<header class="page-hero">
          <p class="eyebrow">Evaluation</p>
          <h1 class="page-title">Evaluation report not found</h1>
          <p class="page-lede">${escapeHtml(err.message)}</p>
        </header>
        <div class="panel"><p class="eq-card-answer">Run <code>py scripts/evaluate.py</code> from the project root to produce <code>reports/evaluation.json</code>, then reload this page.</p></div>`;
      });
  }

  function ensureEvaluation() {
    if (state.evaluation) return Promise.resolve(state.evaluation);
    if (!evaluationPromise) {
      evaluationPromise = api("/api/evaluation")
        .then((report) => {
          state.evaluation = report;
          return report;
        })
        .catch((err) => {
          evaluationPromise = null;
          throw err;
        });
    }
    return evaluationPromise;
  }

  function deltaInfo(delta, kind, lowerIsBetter = false) {
    const eps = kind === "time" ? 400 : 0.0005;
    const beneficial = lowerIsBetter ? -delta : delta;
    const tone = Math.abs(delta) < eps ? "is-flat" : beneficial > 0 ? "is-good" : "is-bad";
    const sign = delta > 0 ? "+" : delta < 0 ? "−" : "";
    const abs = Math.abs(delta);
    const text = kind === "time" ? `${sign}${(abs / 1000).toFixed(1)} s` : `${sign}${(abs * 100).toFixed(1)} pts`;
    return { tone, text };
  }

  function barWidth(value, kind) {
    if (value === null || value === undefined) return "0.0";
    if (kind === "time") return clampPct(value / 45000);
    return clampPct(value);
  }

  function kpiBarRow(label, value, kind, tone) {
    return `<div class="kpi-bar-row">
      <span>${label}</span>
      <span class="bar-track"><span class="bar-fill ${tone}" style="width:${barWidth(value, kind)}%"></span></span>
    </div>`;
  }

  function kpiCardMarkup(opts) {
    const d = deltaInfo(opts.delta, opts.kind, !!opts.lower);
    return `<article class="kpi-card">
      <div class="kpi-label">
        <h3>${escapeHtml(opts.label)}</h3>
        <span class="kpi-hint">${escapeHtml(opts.hint || "")}</span>
      </div>
      <div class="kpi-values">
        <span class="kpi-val is-baseline">${escapeHtml(opts.baseText)}</span>
        <span class="kpi-arrow" aria-hidden="true">→</span>
        <span class="kpi-val is-improved">${escapeHtml(opts.impText)}</span>
        <span class="kpi-delta ${d.tone}">${escapeHtml(d.text)}</span>
      </div>
      <div class="kpi-bars">
        ${kpiBarRow("Base", opts.baseValue, opts.kind === "time" ? "time" : "ratio", "is-baseline")}
        ${kpiBarRow("New", opts.impValue, opts.kind === "time" ? "time" : "ratio", "is-improved")}
      </div>
      <p class="kpi-foot">${escapeHtml(opts.foot || "")}</p>
    </article>`;
  }

  function metricCell(value, max = 1) {
    if (value === null || value === undefined) return `<td class="num-cell">—</td>`;
    const width = clampPct(value / max);
    return `<td class="metric-cell">
      <div class="metric-num"><span>${fmtRatio(value)}</span></div>
      <div class="bar-track"><div class="bar-fill is-improved" style="width:${width}%"></div></div>
    </td>`;
  }

  const COMPARISON_METRICS = [
    { key: "pass_rate_overall", name: "Pass rate — all questions", sub: "answerable and unanswerable together", kind: "ratio" },
    { key: "pass_rate_answerable", name: "Pass rate — answerable", sub: "required facts + clean + cited in-gold source", kind: "ratio" },
    { key: "abstention_rate", name: "Abstention — unanswerable", sub: "refused with zero citations", kind: "ratio" },
    { key: "fact_coverage", name: "Fact coverage", sub: "share of required fact groups found in the final answer", kind: "ratio" },
    { key: "full_fact_coverage_rate", name: "Answers with every required fact", sub: "all fact groups matched", kind: "ratio" },
    { key: "cites_gold_rate", name: "Cites a gold source", sub: "answerable questions with at least one gold citation", kind: "ratio" },
    { key: "citation_precision", name: "Citation precision", sub: "cited passages whose document is a gold document", kind: "ratio" },
    { key: "grounded_answer_rate", name: "Answered, not refused", sub: "answerable questions that received an answer", kind: "ratio" },
    { key: "mean_latency_ms", name: "Mean latency", sub: "retrieval + Groq API generation", kind: "time", lower: true },
    { key: "median_latency_ms", name: "Median latency", sub: "retrieval + Groq API generation", kind: "time", lower: true },
  ];

  function metricRowMarkup(metric, baseValue, impValue) {
    const kind = metric.kind;
    const lower = !!metric.lower;
    const d = deltaInfo(impValue - baseValue, kind, lower);
    const bText = kind === "time" ? fmtSeconds(baseValue) : fmtRatio(baseValue);
    const iText = kind === "time" ? fmtSeconds(impValue) : fmtRatio(impValue);
    const row = (tag, value, tone, text) => `<div class="metric-bar">
      <span class="metric-bar-tag">${tag}</span>
      <span class="bar-track"><span class="bar-fill ${tone}" style="width:${barWidth(value, kind)}%"></span></span>
      <span class="metric-bar-val">${escapeHtml(text)}</span>
    </div>`;
    return `<div class="metric-row">
      <div class="metric-name">${escapeHtml(metric.name)}<small>${escapeHtml(metric.sub)}</small></div>
      <div class="metric-bars">
        ${row("Baseline", baseValue, "is-baseline", bText)}
        ${row("Improved", impValue, "is-improved", iText)}
      </div>
      <span class="metric-delta ${d.tone}">${escapeHtml(d.text)}</span>
    </div>`;
  }

  function evaluationHeroMarkup(report, complete, base, imp) {
    const qCounts = report.questions || {};
    const cats = qCounts.categories || {};
    const total = qCounts.total || 0;
    const provider = report.provider || {};
    const settings = report.settings || {};
    const generated = report.generated_utc || "";
    const runtime = typeof report.runtime_seconds === "number" ? `${Math.round(report.runtime_seconds / 60)} min` : "";
    const catsText = [cats.single_source, cats.multi_source, cats.unanswerable]
      .map((n, i) => (n === undefined ? null : `${n} ${["single-source", "multi-source", "unanswerable"][i]}`))
      .filter(Boolean)
      .join(" · ");
    const rescored = Array.isArray(report.rescoring) && report.rescoring.length > 0;
    const chips = [
      provider.label ? `<span class="meta-chip"><strong>Model</strong> ${escapeHtml(provider.label)}</span>` : "",
      settings.llm_model ? `<span class="meta-chip"><strong>LLM</strong> <code>${escapeHtml(settings.llm_model)}</code></span>` : "",
      settings.embedding_model ? `<span class="meta-chip"><strong>Embeddings</strong> <code>${escapeHtml(settings.embedding_model)}</code></span>` : "",
      total ? `<span class="meta-chip"><strong>Questions</strong> ${total}${catsText ? ` (${escapeHtml(catsText)})` : ""}</span>` : "",
      runtime ? `<span class="meta-chip"><strong>Run time</strong> ${escapeHtml(runtime)}</span>` : "",
      generated ? `<span class="meta-chip"><strong>Finished</strong> ${escapeHtml(generated.replace("T", " ").replace("Z", " UTC"))}</span>` : "",
      rescored ? `<span class="meta-chip"><strong>Scoring</strong> re-scored after run (see docs/IMPROVEMENT.md)</span>` : "",
    ].join("");
    const banner = complete
      ? `<div class="eval-banner is-ok">${icon("shield", 17)}<div><strong>Complete run.</strong> Both pipelines answered the same ${total || 15} questions with the same hosted Groq model at temperature 0${rescored ? "; saved answers were re-scored deterministically after a rubric refinement, with no new model calls" : ""}. Expand any row below to read the exact answers and which sources were cited.</div></div>`
      : `<div class="eval-banner">${icon("info", 17)}<div><strong>Evaluation is still running or incomplete.</strong> ${base.results.length} baseline and ${imp.results.length} improved answers are recorded so far; summary figures appear once both modes finish.</div></div>`;
    return `<header class="page-hero">
        <p class="eyebrow">Evaluation</p>
        <h1 class="page-title">Same questions, same model, <em>two pipelines.</em></h1>
        <p class="page-lede">Every question in <code>evaluation/questions.json</code> was asked twice — once through the baseline and once through the improved pipeline. Answerable questions pass only when every required fact is present, no contradiction is introduced, at least one source is cited and every cited document is a gold source. Unanswerable questions pass only when Sootra refuses and cites nothing.</p>
        <div class="eval-summary-line">${chips}</div>
      </header>
      ${banner}`;
  }

  function evaluationKpisMarkup(base, imp) {
    const bSum = base.summary;
    const iSum = imp.summary;
    const bResults = base.results || [];
    const iResults = imp.results || [];
    const bPassed = bResults.filter((r) => r.passed).length;
    const iPassed = iResults.filter((r) => r.passed).length;
    const bAns = bResults.filter((r) => r.answerable);
    const iAns = iResults.filter((r) => r.answerable);
    const bUn = bResults.filter((r) => !r.answerable);
    const iUn = iResults.filter((r) => !r.answerable);
    const bAnsPass = bAns.filter((r) => r.passed).length;
    const iAnsPass = iAns.filter((r) => r.passed).length;
    const bUnPass = bUn.filter((r) => r.passed).length;
    const iUnPass = iUn.filter((r) => r.passed).length;

    const cards = [];
    cards.push(
      kpiCardMarkup({
        label: "Pass rate",
        hint: "all questions",
        kind: "ratio",
        baseText: `${bPassed}/${bResults.length}`,
        impText: `${iPassed}/${iResults.length}`,
        baseValue: bSum.pass_rate_overall,
        impValue: iSum.pass_rate_overall,
        delta: iSum.pass_rate_overall - bSum.pass_rate_overall,
        foot: "A pass needs the required facts, a clean answer and only in-gold citations; unanswerable questions must be refused.",
      })
    );
    cards.push(
      kpiCardMarkup({
        label: "Answerable questions",
        hint: "correct facts + cited source",
        kind: "ratio",
        baseText: `${bAnsPass}/${bAns.length}`,
        impText: `${iAnsPass}/${iAns.length}`,
        baseValue: bSum.pass_rate_answerable,
        impValue: iSum.pass_rate_answerable,
        delta: iSum.pass_rate_answerable - bSum.pass_rate_answerable,
        foot: "Pass requires all required fact groups, no excluded contradiction, at least one citation and every cited document in the gold set.",
      })
    );
    cards.push(
      kpiCardMarkup({
        label: "Abstention",
        hint: "unanswerable questions refused",
        kind: "ratio",
        baseText: `${bUnPass}/${bUn.length}`,
        impText: `${iUnPass}/${iUn.length}`,
        baseValue: bSum.abstention_rate,
        impValue: iSum.abstention_rate,
        delta: iSum.abstention_rate - bSum.abstention_rate,
        foot: "Pass requires Sootra to return the insufficiency message and cite nothing. Baseline has no refusal guardrail.",
      })
    );
    cards.push(
      kpiCardMarkup({
        label: "Citation precision",
        hint: "cited docs in gold set",
        kind: "ratio",
        baseText: fmtRatio(bSum.citation_precision),
        impText: fmtRatio(iSum.citation_precision),
        baseValue: bSum.citation_precision,
        impValue: iSum.citation_precision,
        delta: iSum.citation_precision - bSum.citation_precision,
        foot: "Share of cited passages whose document is one of the question's gold documents (answerable questions with at least one citation).",
      })
    );
    cards.push(
      kpiCardMarkup({
        label: "Fact coverage",
        hint: "required facts present",
        kind: "ratio",
        baseText: fmtRatio(bSum.fact_coverage),
        impText: fmtRatio(iSum.fact_coverage),
        baseValue: bSum.fact_coverage,
        impValue: iSum.fact_coverage,
        delta: iSum.fact_coverage - bSum.fact_coverage,
        foot: "Average share of must-include fact groups matched by the final answer on the 11 answerable questions.",
      })
    );
    const bMed = bSum.median_latency_ms;
    const iMed = iSum.median_latency_ms;
    cards.push(
      kpiCardMarkup({
        label: "Median latency",
        hint: "per answer · Groq API",
        kind: "time",
        lower: true,
        baseText: fmtSeconds(bMed),
        impText: fmtSeconds(iMed),
        baseValue: bMed,
        impValue: iMed,
        delta: iMed - bMed,
        foot: "Retrieval plus Groq API generation. Retrieval-only time and the 9 s free-tier pacing between evaluation calls are excluded. Lower is better.",
      })
    );
    return `<div class="kpi-grid">${cards.join("")}</div>`;
  }

  function evaluationMetricsMarkup(base, imp) {
    const bSum = base.summary;
    const iSum = imp.summary;
    const rows = COMPARISON_METRICS.filter(
      (m) => bSum[m.key] !== null && bSum[m.key] !== undefined && iSum[m.key] !== null && iSum[m.key] !== undefined
    )
      .map((m) => metricRowMarkup(m, bSum[m.key], iSum[m.key]))
      .join("");
    return `<section class="eval-section" aria-labelledby="metrics-title">
      <div class="section-head">
        <span class="section-index">01</span>
        <div>
          <h2 id="metrics-title">Answer quality, before and after</h2>
          <p>All figures come from the same run. Ratios are percentages (higher is better); latency is wall-clock seconds per answered question, including the Groq API call (lower is better).</p>
        </div>
      </div>
      <div class="panel"><div class="metric-list">${rows}</div></div>
    </section>`;
  }

  function retrievalAblationMarkup(report) {
    const variants = Object.entries((report.retrieval_ablation || {}).variants || {});
    if (!variants.length) return "";
    const rows = variants
      .map(([key, variant]) => {
        const s = variant.summary || {};
        const shipped = key === "hybrid_structured";
        return `<tr class="${shipped ? "is-shipped-row" : ""}">
          <td>
            <div class="variant-name">
              <strong>${escapeHtml(variant.label || key)}</strong>
              <small>${escapeHtml(variant.description || "")}</small>
              ${shipped ? `<span class="shipped-tag">Shipped · improved mode</span>` : ""}
            </div>
          </td>
          <td class="num-cell">${escapeHtml(String(variant.chunks ?? "—"))}</td>
          <td class="num-cell">${escapeHtml(String(variant.top_k ?? "—"))}</td>
          ${metricCell(s.fact_recall)}
          ${metricCell(s.full_fact_recall_rate)}
          <td class="num-cell">${fmtRatio(s.gold_doc_hit)}</td>
          <td class="num-cell">${fmtRatio(s.all_gold_docs_hit_rate)}</td>
          ${metricCell(s.mrr)}
        </tr>`;
      })
      .join("");
    const v = (key, metric) => {
      const entry = (report.retrieval_ablation.variants || {})[key];
      const value = entry && entry.summary ? entry.summary[metric] : null;
      return value === null || value === undefined ? "—" : fmtRatio(value);
    };
    const mrr = (key) => {
      const entry = (report.retrieval_ablation.variants || {})[key];
      const value = entry && entry.summary ? entry.summary.mrr : null;
      return value === null || value === undefined ? "—" : Number(value).toFixed(2);
    };
    return `<section class="eval-section" aria-labelledby="ablation-title">
      <div class="section-head">
        <span class="section-index">02</span>
        <div>
          <h2 id="ablation-title">Retrieval ablation</h2>
          <p>Before asking the language model anything, every question was scored against the retrieved passages alone. Fact recall is the share of required fact groups present in the retrieved context; <em>full fact recall</em> counts only questions where every required fact was retrieved; MRR is mean reciprocal rank of the first gold-document passage.</p>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th scope="col">Variant</th>
              <th scope="col">Chunks</th>
              <th scope="col">Top-k</th>
              <th scope="col">Fact recall</th>
              <th scope="col">Full fact recall</th>
              <th scope="col">Gold-doc hit</th>
              <th scope="col">All gold docs</th>
              <th scope="col">MRR</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <div class="callout">
        ${icon("spark", 17)}
        <div><strong>What the ablation shows.</strong> Section-aware chunking alone lifted dense full-fact recall from ${v("dense_fixed", "full_fact_recall_rate")} to ${v("dense_structured", "full_fact_recall_rate")}. Adding BM25 and RRF was the largest single gain: full-fact recall ${v("hybrid_structured", "full_fact_recall_rate")}, gold-doc hit ${v("hybrid_structured", "gold_doc_hit")}, MRR ${mrr("hybrid_structured")}. The cross-encoder reranker raised MRR slightly to ${mrr("hybrid_rerank")} but full-fact recall fell to ${v("hybrid_rerank", "full_fact_recall_rate")} on multi-part questions, so the shipped improved pipeline uses <code>hybrid_structured</code> without reranking.</div>
      </div>
    </section>`;
  }

  function evalSideSummary(entry, tag) {
    if (!entry) {
      return `<span class="eq-side"><span class="eq-side-tag">${tag}</span><span>—</span></span>`;
    }
    const badge = `<span class="result-badge ${entry.passed ? "is-pass" : "is-fail"}">${entry.passed ? "Pass" : "Fail"}</span>`;
    let detail = "";
    if (entry.answerable) {
      detail = `${entry.facts_covered}/${entry.facts_total} facts · ${plural(entry.citation_count || 0, "cite")}`;
    } else {
      detail = entry.abstained ? "refused" : "answered";
    }
    return `<span class="eq-side"><span class="eq-side-tag">${tag}</span>${badge}<span>${escapeHtml(detail)}</span></span>`;
  }

  function evalAnswerCard(entry, mode) {
    const isBase = mode === "baseline";
    const label = isBase
      ? "Baseline · fixed chunks · dense top-4"
      : "Improved · section chunks · hybrid RRF top-6";
    if (!entry) {
      return `<article class="eq-card is-${mode}">
        <div class="eq-card-head"><span class="eq-card-label">${label}</span></div>
        <p class="eq-card-answer">No result recorded for this mode.</p>
      </article>`;
    }
    const res = entry.response || {};
    const badge = `<span class="result-badge ${entry.passed ? "is-pass" : "is-fail"}">${entry.passed ? "Pass" : "Fail"}</span>`;
    let answer;
    if (entry.refused) {
      const trigger = entry.refusal_trigger ? ` · ${REFUSAL_TRIGGERS[entry.refusal_trigger] || entry.refusal_trigger}` : "";
      answer = `<div class="eq-card-answer is-refusal"><strong>Refused${escapeHtml(trigger)}:</strong> ${escapeHtml(entry.answer)}</div>`;
    } else {
      answer = `<div class="eq-card-answer">${escapeHtml(entry.answer)}</div>`;
    }
    const metas = [];
    if (entry.answerable) {
      metas.push(`Facts <strong>${entry.facts_covered}/${entry.facts_total}</strong>`);
      const excluded = entry.excluded_matches || [];
      metas.push(
        excluded.length
          ? `<span class="is-bad">Contradiction: ${escapeHtml(excluded.join(", "))}</span>`
          : "Contradiction <strong>none</strong>"
      );
      metas.push(`Citations <strong>${entry.citation_count}</strong>`);
      metas.push(`In gold <strong>${entry.cited_in_gold}</strong>`);
      if (entry.citations_outside_gold > 0) {
        metas.push(`<span class="is-bad">Outside gold ${entry.citations_outside_gold}</span>`);
      }
    } else {
      metas.push(`Abstained <strong>${entry.abstained ? "yes" : "no"}</strong>`);
      metas.push(`Citations <strong>${entry.citation_count}</strong>`);
      if (entry.refusal_trigger) {
        metas.push(`Trigger <strong>${escapeHtml(REFUSAL_TRIGGERS[entry.refusal_trigger] || entry.refusal_trigger)}</strong>`);
      }
    }
    metas.push(`Latency <strong>${escapeHtml(fmtMs(entry.latency_ms))}</strong>`);
    const guardrail = res.guardrail || {};
    if (isBase) {
      metas.push(`Guardrail <strong>off</strong>`);
    } else if (guardrail.attribution) {
      metas.push(`Guardrail <strong>${escapeHtml(attributionLabel(guardrail.attribution))}</strong>`);
    }
    const citations = res.citations || [];
    const citedLines = citations
      .map((c) => {
        const loc = [c.section_path || c.section, c.page ? `p. ${c.page}` : ""].filter(Boolean).join(", ");
        return `<div><b>[${citeLabel(c.citation_number, mode)}]</b> ${escapeHtml(c.doc_title)} — ${escapeHtml(loc || c.doc_filename)}</div>`;
      })
      .join("");
    const citedBlock = citations.length ? `<div class="eq-sources"><b>Cited:</b>${citedLines}</div>` : "";
    return `<article class="eq-card is-${mode}">
      <div class="eq-card-head"><span class="eq-card-label">${label}</span>${badge}</div>
      ${answer}
      ${citedBlock}
      <div class="eq-meta">${metas.map((m) => `<span>${m}</span>`).join("")}</div>
    </article>`;
  }

  function evaluationQuestionsMarkup(report, base, imp) {
    const baseMap = new Map((base.results || []).map((r) => [r.question_id, r]));
    const impMap = new Map((imp.results || []).map((r) => [r.question_id, r]));
    const ids = Array.from(new Set([...baseMap.keys(), ...impMap.keys()]));
    if (!ids.length) return "";
    const rows = ids
      .map((id) => {
        const b = baseMap.get(id);
        const i = impMap.get(id);
        const entry = i || b;
        const category = CATEGORY_LABELS[entry.category] || entry.category || "";
        const label = entry.label || entry.question || id;
        const question = entry.question || label;
        const notes = entry.notes ? `<p class="eq-sources" style="margin-top:10px"><b>Scoring note:</b> ${escapeHtml(entry.notes)}</p>` : "";
        return `<details class="eval-q">
          <summary>
            <span class="eq-id">${escapeHtml(id)}</span>
            <span class="eq-main">
              <span class="eq-label">${escapeHtml(label)}</span>
              <span class="eq-cat">${escapeHtml(category)}</span>
            </span>
            ${evalSideSummary(b, "Baseline")}
            ${evalSideSummary(i, "Improved")}
            <span class="eq-chevron" aria-hidden="true">${icon("chevron", 18)}</span>
          </summary>
          <div class="eval-q-body">
            <p class="eq-question">${escapeHtml(question)}</p>
            <div class="eq-grid">
              ${evalAnswerCard(b, "baseline")}
              ${evalAnswerCard(i, "improved")}
            </div>
            ${notes}
          </div>
        </details>`;
      })
      .join("");
    return `<section class="eval-section" aria-labelledby="questions-title">
      <div class="section-head">
        <span class="section-index">03</span>
        <div>
          <h2 id="questions-title">Question by question</h2>
          <p>Open any row to read both answers side by side with the fact-group score, contradiction check, citations, guardrail outcome and latency. Every answer was also reviewed by hand; the written analysis is in <code>docs/IMPROVEMENT.md</code>.</p>
        </div>
      </div>
      <div class="eval-questions">${rows}</div>
    </section>`;
  }

  function scoringRulesMarkup(report) {
    const qCounts = report.questions || {};
    const cats = qCounts.categories || {};
    const ans = (cats.single_source || 0) + (cats.multi_source || 0);
    const un = cats.unanswerable || 0;
    return `<section class="eval-section" aria-labelledby="rules-title">
      <div class="section-head">
        <span class="section-index">04</span>
        <div>
          <h2 id="rules-title">How an answer is scored</h2>
          <p>Scoring is deterministic and regex-based, so the run can be reproduced. The rules below are applied by <code>sootra/evaluation.py</code> to the final answer returned to the user — after the improved guardrail has run.</p>
        </div>
      </div>
      <div class="rule-grid">
        <article class="rule-card">
          <h3>Answerable questions · ${ans}</h3>
          <p><strong>Pass</strong> when all four hold: (1) the answer is not refused; (2) every <code>must_include</code> regex group in <code>evaluation/questions.json</code> matches; (3) no <code>must_exclude</code> pattern matches a known contradiction (for example “200 °C” for wool, or “CIF (Free On Board)”); (4) at least one citation is returned and every cited passage belongs to a gold document.</p>
        </article>
        <article class="rule-card">
          <h3>Unanswerable questions · ${un}</h3>
          <p><strong>Pass</strong> when Sootra refuses <em>and</em> returns zero citations. Any figure invented from outside the corpus fails, even if the model adds a source label. On answerable questions, a refusal also fails, because the handbook contained the answer.</p>
        </article>
        <article class="rule-card">
          <h3>Fact groups and contradiction checks</h3>
          <p>Each answerable question lists 3–5 required fact groups; a group may accept several equivalent wordings. <code>must_exclude</code> catches specific wrong facts seen in baseline answers so that a contradiction cannot pass just because the right words also appear. Regex matching normalises case, punctuation and dashes.</p>
        </article>
        <article class="rule-card">
          <h3>What is not captured automatically</h3>
          <p>Citation precision is checked at document level, so a model can cite the right document at the wrong section and still score as in-gold (Q07 cites the sample care label; Q09 cites the claims checklist for the GRS threshold). Regexes can also miss a correct paraphrase — post-run rubric refinements and their effect are logged in the <code>rescoring</code> block of <code>reports/evaluation.json</code>. Latency is wall-clock on this machine and includes the Groq API call.</p>
        </article>
      </div>
    </section>`;
  }

  function renderEvaluation(report) {
    const container = $("#evaluation-content");
    if (!container) return;
    const comp = report.answer_comparison || {};
    const base = comp.baseline || { results: [] };
    const imp = comp.improved || { results: [] };
    const complete = report.status === "complete" && base.summary && imp.summary;
    const parts = [evaluationHeroMarkup(report, complete, base, imp)];
    if (complete) {
      parts.push(evaluationKpisMarkup(base, imp));
      parts.push(evaluationMetricsMarkup(base, imp));
    }
    parts.push(retrievalAblationMarkup(report));
    if ((base.results || []).length || (imp.results || []).length) {
      parts.push(evaluationQuestionsMarkup(report, base, imp));
    }
    parts.push(scoringRulesMarkup(report));
    container.innerHTML = parts.join("");
  }

  // ------------------------------------------------------------- method view
  function hydrateMethod(report) {
    const variants = (report.retrieval_ablation || {}).variants || {};
    const v = (key, metric) => {
      const entry = variants[key];
      const value = entry && entry.summary ? entry.summary[metric] : null;
      return value === null || value === undefined ? null : value;
    };
    const pct = (value) => (value === null ? "—" : fmtRatio(value));
    const num = (key, metric, digits = 2) => {
      const value = v(key, metric);
      return value === null ? "—" : Number(value).toFixed(digits);
    };
    const comp = report.answer_comparison || {};
    const bSum = comp.baseline ? comp.baseline.summary : null;
    const iSum = comp.improved ? comp.improved.summary : null;
    const bRes = comp.baseline ? comp.baseline.results || [] : [];
    const iRes = comp.improved ? comp.improved.results || [] : [];

    const chunk = $("#evidence-chunking");
    if (chunk && v("dense_fixed", "full_fact_recall_rate") !== null && v("dense_structured", "full_fact_recall_rate") !== null) {
      chunk.innerHTML = `<strong>Measured (dense-only ablation):</strong> full-fact recall ${pct(v("dense_fixed", "full_fact_recall_rate"))} → ${pct(v("dense_structured", "full_fact_recall_rate"))}; gold-doc hit ${pct(v("dense_fixed", "gold_doc_hit"))} → ${pct(v("dense_structured", "gold_doc_hit"))}; MRR ${num("dense_structured", "mrr")} vs ${num("dense_fixed", "mrr")}.`;
    }
    const hybrid = $("#evidence-hybrid");
    if (hybrid && v("hybrid_structured", "full_fact_recall_rate") !== null && v("dense_structured", "full_fact_recall_rate") !== null) {
      hybrid.innerHTML = `<strong>Measured:</strong> full-fact recall ${pct(v("dense_structured", "full_fact_recall_rate"))} → ${pct(v("hybrid_structured", "full_fact_recall_rate"))}; gold-doc hit ${pct(v("dense_structured", "gold_doc_hit"))} → ${pct(v("hybrid_structured", "gold_doc_hit"))}; MRR ${num("dense_structured", "mrr")} → ${num("hybrid_structured", "mrr")}.`;
    }
    const rerank = $("#evidence-rerank");
    if (rerank && v("hybrid_rerank", "full_fact_recall_rate") !== null && v("hybrid_structured", "full_fact_recall_rate") !== null) {
      rerank.innerHTML = `<strong>Measured:</strong> MRR ${num("hybrid_structured", "mrr", 3)} → ${num("hybrid_rerank", "mrr", 3)}, but full-fact recall ${pct(v("hybrid_structured", "full_fact_recall_rate"))} → ${pct(v("hybrid_rerank", "full_fact_recall_rate"))}. Kept only as the <code>hybrid_rerank</code> ablation variant.`;
    }
    const guard = $("#evidence-guardrail");
    if (guard && bSum && iSum) {
      const bPass = bRes.filter((r) => r.passed).length;
      const iPass = iRes.filter((r) => r.passed).length;
      guard.innerHTML = `<strong>Measured (end to end, 15 questions):</strong> pass rate ${pct(bSum.pass_rate_overall)} → ${pct(iSum.pass_rate_overall)} (${bPass} → ${iPass} of ${bRes.length}); unanswerable refused ${pct(bSum.abstention_rate)} → ${pct(iSum.abstention_rate)}; answers citing a gold source ${pct(bSum.cites_gold_rate)} → ${pct(iSum.cites_gold_rate)}.`;
    }
  }

  // ------------------------------------------------------------ event wiring
  function bindEvents() {
    document.addEventListener("click", (event) => {
      const navBtn = event.target.closest(".nav-link");
      if (navBtn) {
        showView(navBtn.dataset.view);
        return;
      }
      const brand = event.target.closest(".brand");
      if (brand) {
        event.preventDefault();
        showView("chat");
        return;
      }
      const modeBtn = event.target.closest(".mode-btn");
      if (modeBtn) {
        setMode(modeBtn.dataset.mode);
        return;
      }
      const sampleBtn = event.target.closest(".sample-chip");
      if (sampleBtn && !sampleBtn.disabled) {
        const sample = state.samples.find((s) => s.id === sampleBtn.dataset.sampleId);
        if (sample) sendQuestion(sample.question);
        return;
      }
      const citeBtn = event.target.closest(".cite-chip");
      if (citeBtn) {
        const msg = citeBtn.closest(".msg-assistant");
        const card = msg ? document.getElementById(`src-${msg.id}-${citeBtn.dataset.cite}`) : null;
        if (card) {
          scrollToElement(card, "center");
          card.classList.remove("is-flash");
          // restart the highlight animation
          void card.offsetWidth;
          card.classList.add("is-flash");
          setTimeout(() => card.classList.remove("is-flash"), 1600);
        }
        return;
      }
      const retryBtn = event.target.closest(".retry-btn");
      if (retryBtn) {
        const msgId = retryBtn.dataset.retry;
        const saved = state.retry.get(msgId);
        if (saved && !state.busy) {
          const article = document.getElementById(msgId);
          if (article) article.remove();
          state.retry.delete(msgId);
          runAssistant(saved.question, saved.mode);
        }
        return;
      }
      const newBtn = event.target.closest("#new-chat-btn");
      if (newBtn) newConversation();
    });

    const composer = $("#composer");
    if (composer) {
      composer.addEventListener("submit", (event) => {
        event.preventDefault();
        const input = $("#question-input");
        sendQuestion(input ? input.value : "");
      });
    }

    const input = $("#question-input");
    if (input) {
      input.addEventListener("input", () => {
        autoGrow();
        updateCharCount();
      });
      input.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
          event.preventDefault();
          sendQuestion(input.value);
        }
      });
    }

    window.addEventListener("hashchange", () => {
      const target = (location.hash || "#chat").replace(/^#/, "") || "chat";
      if (target !== state.view) showView(target, false);
    });

    window.addEventListener("resize", () => {
      updateModeUI();
    });
  }

  async function init() {
    bindEvents();
    const initial = (location.hash || "#chat").replace(/^#/, "") || "chat";
    showView(["chat", "evaluation", "method"].includes(initial) ? initial : "chat", false);
    setMode("improved");
    renderWelcome();

    try {
      const [health, samplesData, docsData] = await Promise.all([
        api("/api/health"),
        api("/api/samples"),
        api("/api/documents"),
      ]);
      state.health = health;
      state.samples = samplesData.samples || [];
      state.docs = docsData.documents || [];
      applyHealth();
      renderDocs();
      if (state.messagesCount === 0) renderWelcome();
      if (health.evaluation_available) {
        ensureEvaluation()
          .then((report) => {
            hydrateMethod(report);
            if (state.view === "evaluation") renderEvaluation(report);
          })
          .catch(() => {
            /* the Evaluation tab shows its own message when opened */
          });
      }
    } catch (err) {
      setHealthError(err.message);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
