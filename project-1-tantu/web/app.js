/* Tantu front-end — vanilla JS, no build step. */
(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const state = {
    view: "search",
    health: null,
    samples: [],
    benchmark: null,
    benchmarkPromise: null,
    activeQuery: null,
    settings: { flipTta: true, colorAlphaPct: 0, topK: 5 },
    requestId: 0,
    settingsTimer: null,
    toastTimer: null,
  };

  let emptyQueryHTML = "";
  let emptyResultsHTML = "";

  const els = {};
  const ICON_ARROW =
    '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3 8h9M8.5 4.5 12 8l-3.5 3.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  /* ------------------------------------------------------------------ utils */

  const esc = (value) =>
    String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[ch]);

  const imageUrl = (filename) => `/images/${encodeURIComponent(filename)}`;
  const clampPct = (value) => Math.max(0, Math.min(100, Number(value) || 0));
  const fmtPct1 = (fraction) => `${(Number(fraction) * 100).toFixed(1)}%`;
  const fmtPct0 = (fraction) => `${Math.round(Number(fraction) * 100)}%`;
  const fmtPts = (fraction) => `${(Number(fraction) * 100).toFixed(1)}`;
  const signedPts = (fraction) =>
    `${fraction >= 0 ? "+" : "−"}${Math.abs(Number(fraction) * 100).toFixed(1)}`;
  const signedNum = (value, digits = 1) =>
    `${value >= 0 ? "+" : "−"}${Math.abs(Number(value)).toFixed(digits)}`;
  const fmtInt = (value) => Number(value).toLocaleString("en-US");
  const fmtMs = (value) => (value >= 10 ? `${Math.round(value)}` : Number(value).toFixed(2));
  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

  function showToast(message) {
    if (!els.toast) return;
    els.toast.textContent = message;
    els.toast.hidden = false;
    els.toast.style.animation = "none";
    void els.toast.offsetWidth;
    els.toast.style.animation = "";
    window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(() => {
      els.toast.hidden = true;
    }, 4200);
  }

  async function fetchJSON(url, options) {
    const response = await fetch(url, options);
    let data = null;
    try {
      data = await response.json();
    } catch (_) {
      /* non-JSON error body */
    }
    if (!response.ok) {
      let detail = data && data.detail;
      if (Array.isArray(detail)) {
        detail = detail.map((item) => item.msg || "Invalid value").join(" ");
      }
      throw new Error(detail || `Request failed (HTTP ${response.status}).`);
    }
    return data;
  }

  /* -------------------------------------------------------------- navigation */

  function viewFromHash() {
    const hash = window.location.hash.replace("#", "");
    return ["search", "benchmark", "method"].includes(hash) ? hash : "search";
  }

  function navigate(view) {
    if (location.hash !== `#${view}`) {
      history.pushState(null, "", `#${view}`);
    }
    setView(view, { scroll: true });
  }

  function setView(view, { scroll = false } = {}) {
    if (!["search", "benchmark", "method"].includes(view)) view = "search";
    state.view = view;
    $$(".view").forEach((panel) => {
      const active = panel.dataset.viewPanel === view;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });
    $$(".nav-link").forEach((link) => {
      const active = link.dataset.view === view;
      link.classList.toggle("is-active", active);
      if (active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    if (view === "benchmark") loadBenchmarkView();
    if (view === "method") {
      ensureBenchmark()
        .then(bindMethodData)
        .catch(() => {});
    }
    if (scroll) window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function bindNav() {
    $$(".nav-link").forEach((link) => {
      link.addEventListener("click", () => navigate(link.dataset.view));
    });
    $$("[data-home-link]").forEach((link) => {
      link.addEventListener("click", (event) => {
        event.preventDefault();
        navigate("search");
      });
    });
    window.addEventListener("popstate", () => setView(viewFromHash()));
    window.addEventListener("hashchange", () => setView(viewFromHash()));
  }

  /* ------------------------------------------------------- bootstrap / header */

  function renderHeader() {
    if (!state.health || !els.headerCount) return;
    els.headerCount.textContent = `${fmtInt(state.health.indexed)} pieces · ${state.health.categories} categories`;
  }

  async function loadBootstrap() {
    try {
      const [health, samplePayload] = await Promise.all([
        fetchJSON("/api/health"),
        fetchJSON("/api/samples"),
      ]);
      state.health = health;
      state.samples = samplePayload.samples || [];
      if (health.defaults) {
        state.settings.flipTta = Boolean(health.defaults.flip_tta);
        state.settings.colorAlphaPct = Number(health.defaults.color_alpha_pct);
        state.settings.topK = Number(health.defaults.top_k) || 5;
      }
      renderHeader();
      renderSampleGrid();
    } catch (error) {
      const grid = els.sampleGrid || $("#sample-grid");
      if (grid) {
        grid.innerHTML = `<div class="state-card" style="grid-column:1/-1"><h3>The archive is offline.</h3><p>${esc(
          error.message || "Could not reach the Tantu API."
        )}</p><button class="btn btn-primary" type="button" data-retry-bootstrap>Try again</button></div>`;
      }
      showToast("Could not reach the Tantu API. Is the server running?");
    }
  }

  /* ------------------------------------------------------------ empty state */

  function sampleCardHTML(sample) {
    return `
      <button class="sample-card" type="button" data-sample-id="${sample.id}" aria-label="Search with ${esc(sample.label)}">
        <span class="sample-figure">
          <img src="${esc(sample.image_url)}" alt="${esc(sample.title)}" loading="lazy">
          <span class="sample-cta" aria-hidden="true">Search this piece ${ICON_ARROW}</span>
        </span>
        <span class="sample-info">
          <span class="sample-tag">${esc(sample.tag)}</span>
          <strong>${esc(sample.label)}</strong>
        </span>
      </button>`;
  }

  function renderSampleGrid() {
    const grid = els.sampleGrid || $("#sample-grid");
    if (!grid) return;
    els.sampleGrid = grid;
    grid.innerHTML = state.samples.map(sampleCardHTML).join("");
  }

  function resetToEmpty() {
    state.requestId += 1;
    if (state.activeQuery && state.activeQuery.previewUrl && state.activeQuery.kind === "file") {
      URL.revokeObjectURL(state.activeQuery.previewUrl);
    }
    state.activeQuery = null;
    window.clearTimeout(state.settingsTimer);
    els.queryPanel.innerHTML = emptyQueryHTML;
    els.resultsArea.innerHTML = emptyResultsHTML;
    els.resultsArea.setAttribute("aria-busy", "false");
    els.sampleGrid = $("#sample-grid");
    renderSampleGrid();
  }

  /* ----------------------------------------------------------- query handling */

  function contextChipsHTML(metaLike) {
    const alphaPct = Math.round((metaLike.color_alpha ?? 0) * 100);
    const topK = metaLike.top_k ?? state.settings.topK;
    const candidates = metaLike.candidates ?? topK;
    const chips = [
      `<span class="context-chip is-model">${esc(metaLike.model_label || "FashionSigLIP")}</span>`,
      `<span class="context-chip ${metaLike.flip_tta ? "is-on" : ""}">${
        metaLike.flip_tta ? "Flip TTA on" : "Single view"
      }</span>`,
      `<span class="context-chip ${alphaPct > 0 ? "is-on" : ""}">${
        alphaPct > 0 ? `Colour re-rank ${alphaPct}%` : "Visual only"
      }</span>`,
      `<span class="context-chip">${
        candidates > topK ? `Top ${candidates} → ${topK}` : `Top ${topK} exact`
      }</span>`,
    ];
    return `<span class="context-label">Retrieval</span>${chips.join("")}`;
  }

  function currentSettingsSummary() {
    const parts = [];
    if (state.settings.flipTta) parts.push("Flip TTA");
    if (state.settings.colorAlphaPct > 0) parts.push(`Colour ${state.settings.colorAlphaPct}%`);
    return parts.length ? parts.join(" · ") : "Visual only";
  }

  function queryPanelHTML(active) {
    const meta = active.meta;
    const isSample = active.kind === "sample";
    const title = meta.label || "Uploaded image";
    const datasetTitle = meta.title && meta.title !== title ? meta.title : "";
    const tags = [];
    if (meta.article_type) tags.push(`<span class="tag tag-accent">${esc(meta.article_type)}</span>`);
    if (meta.base_color) tags.push(`<span class="tag">${esc(meta.base_color)}</span>`);
    if (meta.gender) tags.push(`<span class="tag">${esc(meta.gender)}</span>`);
    if (!isSample) tags.push(`<span class="tag">${esc(fileSizeLabel(active.file.size))}</span>`);
    const note = isSample
      ? "Catalogue sample · the exact piece is excluded from its own results."
      : "Uploaded image · read in memory and never added to the archive.";

    return `
      <div class="query-active">
        <figure class="query-figure">
          <img src="${esc(active.previewUrl)}" alt="Query image: ${esc(title)}">
          <span class="query-flag">Your query</span>
        </figure>
        <div class="query-copy">
          <p class="eyebrow eyebrow-tight"><span class="eyebrow-num">A</span> Query piece</p>
          <h2 class="query-title">${esc(title)}</h2>
          ${datasetTitle ? `<p class="query-dataset-title">${esc(datasetTitle)}</p>` : ""}
          <div class="tag-row">${tags.join("")}</div>
          <p class="query-note">${note}</p>
        </div>
        <div class="query-actions">
          <button class="btn btn-primary" id="replace-btn" type="button">
            ${isSample ? "Try another image" : "Choose a different image"} ${ICON_ARROW}
          </button>
          <button class="btn btn-quiet" id="reset-btn" type="button">Back to samples</button>
        </div>
        <details class="settings" id="settings-details">
          <summary>
            <span class="summary-label">Retrieval settings</span>
            <span class="summary-right"><span id="settings-summary"></span><span class="summary-icon" aria-hidden="true">+</span></span>
          </summary>
          <div class="settings-body">
            <label class="toggle-row" for="flip-toggle">
              <span class="toggle-copy">
                <strong>Flip test-time augmentation</strong>
                <small>Average the image with its horizontal mirror before matching.</small>
              </span>
              <input class="switch" id="flip-toggle" type="checkbox">
            </label>
            <div class="range-row">
              <div class="range-head">
                <label class="range-copy" for="alpha-range">
                  <strong>Colour re-rank weight</strong>
                  <small>Share of the foreground CIELAB histogram in the final score.</small>
                </label>
                <output id="alpha-output" for="alpha-range">0%</output>
              </div>
              <input id="alpha-range" type="range" min="0" max="30" step="5" value="15">
            </div>
            <p class="settings-hint">Flip TTA is on by default. Colour re-ranking is off by default because it lowered dev Precision@5 at every non-zero weight; raise it to compare. Any change re-runs this query.</p>
          </div>
        </details>
      </div>`;
  }

  function fileSizeLabel(bytes) {
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  function syncSettingsUI() {
    const toggle = $("#flip-toggle");
    const range = $("#alpha-range");
    const output = $("#alpha-output");
    const summary = $("#settings-summary");
    if (toggle) toggle.checked = state.settings.flipTta;
    if (range) range.value = String(state.settings.colorAlphaPct);
    if (output) output.textContent = `${state.settings.colorAlphaPct}%`;
    if (summary) summary.textContent = currentSettingsSummary();
  }

  function bindQueryPanel() {
    const replace = $("#replace-btn");
    if (replace) replace.addEventListener("click", () => els.fileInput.click());

    const reset = $("#reset-btn");
    if (reset) reset.addEventListener("click", resetToEmpty);

    const toggle = $("#flip-toggle");
    if (toggle) {
      toggle.addEventListener("change", () => {
        state.settings.flipTta = toggle.checked;
        syncSettingsUI();
        scheduleRerun();
      });
    }

    const range = $("#alpha-range");
    if (range) {
      range.addEventListener("input", () => {
        state.settings.colorAlphaPct = Number(range.value);
        syncSettingsUI();
        scheduleRerun();
      });
    }
    syncSettingsUI();
  }

  function scheduleRerun() {
    window.clearTimeout(state.settingsTimer);
    state.settingsTimer = window.setTimeout(() => {
      if (state.activeQuery) runSearch();
    }, 180);
  }

  function renderQueryPanel() {
    if (!state.activeQuery) return;
    els.queryPanel.innerHTML = queryPanelHTML(state.activeQuery);
    bindQueryPanel();
  }

  function selectSample(sample) {
    if (!sample) return;
    if (state.activeQuery && state.activeQuery.kind === "file" && state.activeQuery.previewUrl) {
      URL.revokeObjectURL(state.activeQuery.previewUrl);
    }
    state.activeQuery = {
      kind: "sample",
      sampleId: sample.id,
      previewUrl: sample.image_url,
      meta: {
        source: "sample",
        label: sample.label,
        title: sample.title,
        article_type: sample.article_type,
        base_color: sample.base_color,
        gender: sample.gender,
      },
    };
    renderQueryPanel();
    runSearch();
  }

  function handleFile(file) {
    if (!file) return;
    const allowed = ["image/jpeg", "image/png", "image/webp"];
    const looksAllowed = file.type ? allowed.includes(file.type) : /\.(jpe?g|png|webp)$/i.test(file.name);
    if (!looksAllowed) {
      showToast("Please choose a JPG, PNG or WebP image.");
      return;
    }
    if (file.size === 0) {
      showToast("That file is empty. Choose another image.");
      return;
    }
    if (file.size > 12 * 1024 * 1024) {
      showToast("That image is over 12 MB. Try a smaller file.");
      return;
    }
    if (state.activeQuery && state.activeQuery.kind === "file" && state.activeQuery.previewUrl) {
      URL.revokeObjectURL(state.activeQuery.previewUrl);
    }
    state.activeQuery = {
      kind: "file",
      file,
      previewUrl: URL.createObjectURL(file),
      meta: {
        source: "upload",
        label: file.name,
        title: file.name,
        article_type: null,
        base_color: null,
        gender: null,
      },
    };
    if (state.view !== "search") navigate("search");
    renderQueryPanel();
    runSearch();
  }

  /* ------------------------------------------------------------ search calls */

  function resultsHeadHTML() {
    return `
      <div class="results-head">
        <div>
          <p class="eyebrow"><span class="eyebrow-num">B</span> Nearest neighbours</p>
          <h2>Five pieces, <em>closest</em> in look.</h2>
        </div>
        <div class="results-side">
          <span class="live-pill"><span class="live-dot" aria-hidden="true"></span><span id="latency-pill">Searching</span></span>
          <p class="results-intro" id="results-intro"></p>
        </div>
      </div>`;
  }

  function contextFromSettings() {
    const meta = state.health || {};
    return {
      model_label: meta.model || "Marqo-FashionSigLIP",
      flip_tta: state.settings.flipTta,
      color_alpha: state.settings.colorAlphaPct / 100,
      candidates: state.settings.colorAlphaPct > 0 ? 50 : state.settings.topK,
      top_k: state.settings.topK,
    };
  }

  function resultsLoadingHTML() {
    const skeletons = Array.from({ length: 5 }, () => `
      <div class="skeleton-card" aria-hidden="true">
        <div class="sk-figure"></div>
        <div class="sk-line short"></div>
        <div class="sk-line mid"></div>
        <div class="sk-line"></div>
      </div>`).join("");
    return `
      ${resultsHeadHTML()}
      <div class="context-bar">${contextChipsHTML(contextFromSettings())}</div>
      <div class="skeleton-grid" aria-hidden="true">${skeletons}</div>
      <div class="searching-note"><span class="spinner" aria-hidden="true"></span><span>Encoding the image${
        state.settings.colorAlphaPct > 0 ? ", reading its colour" : ""
      } and comparing ${fmtInt((state.health && state.health.indexed) || 1000)} pieces…</span></div>`;
  }

  function setResultsLoading() {
    els.resultsArea.setAttribute("aria-busy", "true");
    els.resultsArea.innerHTML = resultsLoadingHTML();
  }

  function resultCardHTML(result, index) {
    const hasColor = result.color_pct !== null && result.color_pct !== undefined;
    const score = clampPct(result.score_pct);
    const parts = hasColor
      ? `Visual <b>${Number(result.visual_pct).toFixed(1)}</b> · Colour <b>${Number(result.color_pct).toFixed(1)}</b> · ${esc(result.gender)}`
      : `Visual cosine <b>${Number(result.visual_pct).toFixed(1)}</b> · ${esc(result.gender)}`;
    const alt = `${result.title} — ${result.article_type} in ${result.base_color}`;
    return `
      <article class="result-card" style="--i:${index}">
        <div class="result-figure">
          <img src="${esc(result.image_url)}" alt="${esc(alt)}">
          <span class="rank-badge" aria-label="Rank ${result.rank}">${String(result.rank).padStart(2, "0")}</span>
          <span class="score-badge">${score.toFixed(1)}<span class="pct">% match</span></span>
        </div>
        <div class="result-info">
          <div class="result-topline">
            ${result.rank === 1 ? '<span class="closest">Closest</span>' : ""}
            <span>${esc(result.article_type)}</span>
            <span class="sep" aria-hidden="true"></span>
            <span class="colour">${esc(result.base_color)}</span>
          </div>
          <h3 class="result-title" title="${esc(result.title)}">${esc(result.title)}</h3>
          <div class="score-meter" aria-hidden="true"><span style="width:${score}%"></span></div>
          <p class="score-parts">${parts}</p>
        </div>
      </article>`;
  }

  function renderResults(data) {
    const { results, meta } = data;
    const alphaPct = Math.round(meta.color_alpha * 100);
    const totalMs = (meta.encode_ms || 0) + (meta.search_ms || 0);
    const intro = alphaPct > 0
      ? "Ranked by a blend of visual and colour similarity."
      : "Ranked by visual cosine similarity alone.";
    const cards = results.map(resultCardHTML).join("");
    const excludedNote = meta.excluded_self
      ? " The query piece itself is excluded from the results."
      : " The uploaded image is not added to the archive.";
    const explanation = alphaPct > 0
      ? `Match = 100 × the final ranking score: ${100 - alphaPct}% visual cosine (${esc(meta.model_label)}) + ${alphaPct}% foreground colour similarity${meta.flip_tta ? ", with flip TTA averaging the query and its mirror" : ""}.`
      : `Match = 100 × visual cosine similarity (${esc(meta.model_label)})${meta.flip_tta ? ", with flip TTA averaging the query and its mirror" : ""}.`;

    els.resultsArea.setAttribute("aria-busy", "false");
    els.resultsArea.innerHTML = `
      ${resultsHeadHTML()}
      <div class="context-bar">${contextChipsHTML(meta)}</div>
      <div class="result-grid" role="list">${cards}</div>
      <p class="results-foot"><strong>How to read the score.</strong> ${explanation}${excludedNote} Retrieval took ${fmtMs(
        totalMs
      )} ms on CPU (encoding ${fmtMs(meta.encode_ms || 0)} ms + search ${fmtMs(meta.search_ms || 0)} ms).</p>`;
    const latency = $("#latency-pill", els.resultsArea);
    const introEl = $("#results-intro", els.resultsArea);
    if (latency) latency.textContent = `${fmtMs(totalMs)} ms · ${fmtInt(meta.catalog_size)} scanned`;
    if (introEl) introEl.textContent = intro;
  }

  function renderSearchError(message) {
    els.resultsArea.setAttribute("aria-busy", "false");
    els.resultsArea.innerHTML = `
      <div class="results-head">
        <div>
          <p class="eyebrow"><span class="eyebrow-num">B</span> Nearest neighbours</p>
          <h2>That search <em>stumbled.</em></h2>
        </div>
      </div>
      <div class="state-card">
        <h3>We could not finish reading that image.</h3>
        <p>${esc(message || "Please try again with a JPG, PNG or WebP image under 12 MB.")}</p>
        <button class="btn btn-primary" type="button" data-retry-search>Try this query again</button>
      </div>`;
  }

  async function runSearch() {
    if (!state.activeQuery) return;
    const active = state.activeQuery;
    const requestId = ++state.requestId;
    setResultsLoading();

    const form = new FormData();
    if (active.kind === "sample") {
      form.append("sample_id", String(active.sampleId));
    } else {
      form.append("file", active.file, active.file.name);
    }
    form.append("top_k", String(state.settings.topK));
    form.append("flip_tta", String(state.settings.flipTta));
    form.append("color_alpha", String(state.settings.colorAlphaPct / 100));

    try {
      const data = await fetchJSON("/api/search", { method: "POST", body: form });
      if (requestId !== state.requestId || state.activeQuery !== active) return;
      renderResults(data);
    } catch (error) {
      if (requestId !== state.requestId || state.activeQuery !== active) return;
      renderSearchError(error.message);
      showToast(error.message || "Search failed. Please try again.");
    }
  }

  function bindFileAndDrop() {
    els.fileInput.addEventListener("change", () => {
      const [file] = els.fileInput.files || [];
      if (file) handleFile(file);
      els.fileInput.value = "";
    });

    // Keyboard activation for the empty-state dropzone label.
    els.queryPanel.addEventListener("keydown", (event) => {
      if (event.target.closest("#dropzone") && (event.key === "Enter" || event.key === " ")) {
        event.preventDefault();
        els.fileInput.click();
      }
    });

    // Drag & drop anywhere over the search workspace.
    const hasFiles = (event) =>
      event.dataTransfer && Array.from(event.dataTransfer.types || []).includes("Files");
    const setDrag = (on) => {
      const zone = $("#dropzone", els.queryPanel);
      if (zone) zone.classList.toggle("is-dragover", on);
      els.workspace.classList.toggle("is-dragging", on);
    };

    els.workspace.addEventListener("dragenter", (event) => {
      if (state.view !== "search" || !hasFiles(event)) return;
      event.preventDefault();
      setDrag(true);
    });
    els.workspace.addEventListener("dragover", (event) => {
      if (state.view !== "search" || !hasFiles(event)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
      setDrag(true);
    });
    els.workspace.addEventListener("dragleave", (event) => {
      if (!els.workspace.contains(event.relatedTarget)) setDrag(false);
    });
    els.workspace.addEventListener("drop", (event) => {
      if (state.view !== "search" || !hasFiles(event)) return;
      event.preventDefault();
      setDrag(false);
      const [file] = event.dataTransfer.files || [];
      if (file) handleFile(file);
    });
  }

  /* ----------------------------------------------------------- benchmark view */

  async function ensureBenchmark() {
    if (state.benchmark) return state.benchmark;
    if (!state.benchmarkPromise) {
      state.benchmarkPromise = fetchJSON("/api/benchmark")
        .then((report) => {
          state.benchmark = report;
          bindMethodData(report);
          return report;
        })
        .catch((error) => {
          state.benchmarkPromise = null;
          throw error;
        });
    }
    return state.benchmarkPromise;
  }

  function bindMethodData(report) {
    const baseline = report.configs.baseline.metrics;
    const improved = report.configs.improved.metrics;
    const relative = report.comparison.relative_delta_pct;
    const values = {
      "base-p5": fmtPct1(baseline.precision_at_5),
      "imp-p5": fmtPct1(improved.precision_at_5),
      "lift-p5": `${relative.precision_at_5 >= 0 ? "+" : "−"}${Math.abs(relative.precision_at_5).toFixed(1)}%`,
    };
    $$("[data-bind]").forEach((node) => {
      const value = values[node.dataset.bind];
      if (value !== undefined) node.textContent = value;
    });
  }

  async function loadBenchmarkView() {
    if (state.benchmark) {
      renderBenchmark(state.benchmark);
      return;
    }
    els.benchmarkContent.innerHTML = `
      <div class="loading-block">
        <span class="spinner" aria-hidden="true"></span>
        <p>Reading the benchmark report…</p>
      </div>`;
    try {
      const report = await ensureBenchmark();
      if (state.view === "benchmark") renderBenchmark(report);
    } catch (error) {
      if (state.view !== "benchmark") return;
      els.benchmarkContent.innerHTML = `
        <div class="state-card">
          <h3>The benchmark report is not available yet.</h3>
          <p>${esc(error.message || "Run scripts/benchmark.py to generate it.")}</p>
          <button class="btn btn-primary" type="button" data-benchmark-retry>Try again</button>
        </div>`;
    }
  }

  function kpiCardHTML({ label, key, base, imp, note }) {
    const basePct = clampPct(base * 100);
    const impPct = clampPct(imp * 100);
    return `
      <div class="kpi">
        <span class="kpi-label">${esc(label)}</span>
        <div class="kpi-values">
          <span class="kpi-base">${(base * 100).toFixed(1)}%</span>
          <span class="kpi-arrow" aria-hidden="true">→</span>
          <span class="kpi-new">${(imp * 100).toFixed(1)}%</span>
        </div>
        <div class="kpi-bar" aria-hidden="true">
          <span class="kpi-bar-fill" style="width:${impPct}%"></span>
          <span class="kpi-bar-base" style="width:${basePct}%"></span>
        </div>
        <p class="kpi-note">${note}</p>
      </div>`;
  }

  function exampleMiniHTML(results) {
    return results.map((row) => {
      const rel = Boolean(row.relevant);
      return `
        <div class="mini-result${rel ? " is-rel" : ""}">
          <div class="mini-figure${rel ? " is-rel" : ""}">
            <img src="${imageUrl(row.filename)}" alt="${esc(`${row.title} — ${row.article_type}`)}" loading="lazy">
            <span class="mini-score">${Math.round(Number(row.score_pct))}%</span>
          </div>
          <span class="mini-rel">${rel ? "Same type" : "Different"}</span>
        </div>`;
    }).join("");
  }

  function exampleCardHTML(example, index, improvedLabel) {
    const q = example.query;
    const base = example.baseline;
    const imp = example.improved;
    return `
      <article class="example-card">
        <div class="example-head">
          <div class="example-query">
            <img src="${imageUrl(q.filename)}" alt="${esc(q.title)}">
            <div>
              <p class="eyebrow">Test query ${String(index + 1).padStart(2, "0")}</p>
              <h3>${esc(q.title)}</h3>
              <p>${esc(q.article_type)} · ${esc(q.base_color)} · query excluded from neighbours</p>
            </div>
          </div>
          <span class="example-delta">+${example.extra_hits} same-type ${example.extra_hits === 1 ? "hit" : "hits"}</span>
        </div>
        <div class="example-rows">
          <div class="example-row">
            <div class="example-row-label">
              <span class="row-tag">Baseline</span>
              <strong>${base.hits_at_5} / 5 same type</strong>
              <small>General CLIP · visual cosine</small>
            </div>
            <div class="mini-results">${exampleMiniHTML(base.results)}</div>
          </div>
          <div class="example-row is-improved">
            <div class="example-row-label">
              <span class="row-tag">Improved</span>
              <strong>${imp.hits_at_5} / 5 same type</strong>
              <small>${esc(improvedLabel || "Final system")}</small>
            </div>
            <div class="mini-results">${exampleMiniHTML(imp.results)}</div>
          </div>
        </div>
      </article>`;
  }

  function renderBenchmark(report) {
    const baseline = report.configs.baseline;
    const improved = report.configs.improved;
    const base = baseline.metrics;
    const imp = improved.metrics;
    const delta = report.comparison.delta;
    const rel = report.comparison.relative_delta_pct;
    const ci = report.comparison.bootstrap_95ci || {};
    const alphaPct = Math.round(improved.color_alpha * 100);
    const baseMs = baseline.latency_ms.total;
    const impMs = improved.latency_ms.total;
    const baseSearch = baseline.latency_ms.search;
    const impSearch = improved.latency_ms.search;

    const ciNote = (key) => {
      const entry = ci[key];
      if (!entry) return `Relative lift <strong>${signedNum(rel[key])}%</strong>`;
      const low = entry.ci_low >= 0 ? `+${fmtPts(entry.ci_low)}` : `−${fmtPts(Math.abs(entry.ci_low))}`;
      const high = entry.ci_high >= 0 ? `+${fmtPts(entry.ci_high)}` : `−${fmtPts(Math.abs(entry.ci_high))}`;
      return `95% CI for lift: <strong>${low} to ${high} pts</strong>`;
    };

    const kpis = [
      kpiCardHTML({ label: "Precision@5", key: "precision_at_5", base: base.precision_at_5, imp: imp.precision_at_5, note: ciNote("precision_at_5") }),
      kpiCardHTML({ label: "mAP@5", key: "map_at_5", base: base.map_at_5, imp: imp.map_at_5, note: ciNote("map_at_5") }),
      kpiCardHTML({ label: "Recall@5", key: "recall_at_5", base: base.recall_at_5, imp: imp.recall_at_5, note: `Relative lift <strong>${signedNum(rel.recall_at_5)}%</strong>` }),
      kpiCardHTML({ label: "Hit rate@5", key: "hit_rate_at_5", base: base.hit_rate_at_5, imp: imp.hit_rate_at_5, note: `Relative lift <strong>${signedNum(rel.hit_rate_at_5)}%</strong>` }),
    ].join("");

    const kpiPanel = `
      <div class="kpi-panel">
        <div class="kpi-head">
          <div>
            <p class="eyebrow">Headline · held-out test split · ${fmtInt(report.dataset.test_queries)} queries</p>
            <h2>Accuracy, with the <em>baseline</em> in view.</h2>
          </div>
          <div class="kpi-headline">
            <strong>${signedPts(delta.precision_at_5)}</strong>
            <span>points Precision@5</span>
          </div>
        </div>
        <div class="kpi-grid">${kpis}</div>
      </div>`;

    const rankingImproved = improved.color_alpha > 0
      ? `${Math.round((1 - improved.color_alpha) * 100)}% visual + ${alphaPct}% colour · top ${improved.candidates} → 5`
      : "Visual cosine only · exact top 5";

    const encodeShare = impMs > 0 ? Math.round((improved.latency_ms.encode / impMs) * 100) : 0;
    const costLead = impMs > baseMs * 1.05
      ? "Accuracy has a price on CPU."
      : impMs < baseMs * 0.95
        ? "The final system is also faster here."
        : "Accuracy came at almost no extra CPU cost.";
    const ttaClause = improved.flip_tta
      ? " Flip TTA encodes the query twice (original and mirror), which is the main reason encoding is slower than the baseline."
      : "";
    const encodePhrase = encodeShare >= 98
      ? "virtually all of the final query time is image encoding (retrieval stays under 0.3 ms)"
      : `about ${encodeShare}% of the final query time is image encoding`;

    const versus = `
      <div class="versus">
        <div class="versus-col">
          <span class="versus-tag">Baseline</span>
          <h3>${esc(baseline.name)}</h3>
          <dl>
            <div><dt>Embedding</dt><dd>${esc(baseline.model_label)}</dd></div>
            <div><dt>Query views</dt><dd>Single centre crop</dd></div>
            <div><dt>Ranking</dt><dd>Visual cosine only · exact top 5</dd></div>
            <div><dt>Query latency</dt><dd>${fmtMs(baseMs)} ms on CPU</dd></div>
          </dl>
        </div>
        <div class="versus-arrow" aria-hidden="true">→</div>
        <div class="versus-col versus-improved">
          <span class="versus-tag">Improved</span>
          <h3>${esc(improved.name)}</h3>
          <dl>
            <div><dt>Embedding</dt><dd>${esc(improved.model_label)}</dd></div>
            <div><dt>Query views</dt><dd>${improved.flip_tta ? "Original + horizontal mirror" : "Single centre crop"}</dd></div>
            <div><dt>Ranking</dt><dd>${esc(rankingImproved)}</dd></div>
            <div><dt>Query latency</dt><dd>${fmtMs(impMs)} ms on CPU</dd></div>
          </dl>
        </div>
      </div>
      <div class="latency-strip" style="margin-top:16px">
        <span class="latency-mark" aria-hidden="true">i</span>
        <span><strong>${costLead}</strong> One query takes about ${fmtMs(baseMs)} ms at baseline and ${fmtMs(impMs)} ms with the final system. Retrieval alone is ${fmtMs(baseSearch)} ms → ${fmtMs(impSearch)} ms; ${encodePhrase}.${ttaClause}</span>
      </div>`;

    const order = report.ablation_order || ["baseline", "general_clip_flip", "fashion_siglip", "fashion_siglip_flip", "improved"];
    const rows = order.map((id) => report.configs[id]).filter(Boolean);
    const showColour = rows.some((row) => row.color_alpha > 0);
    const best = {
      precision_at_5: Math.max(...rows.map((row) => row.metrics.precision_at_5)),
      map_at_5: Math.max(...rows.map((row) => row.metrics.map_at_5)),
      recall_at_5: Math.max(...rows.map((row) => row.metrics.recall_at_5)),
      hit_rate_at_5: Math.max(...rows.map((row) => row.metrics.hit_rate_at_5)),
    };
    const cell = (row, key) => {
      const value = row.metrics[key];
      const isBest = Math.abs(value - best[key]) < 1e-9;
      return `<td class="num${isBest ? " is-best" : ""}">${fmtPct1(value)}</td>`;
    };
    const ablationRows = rows.map((row) => {
      const rowClass = row.id === "improved" ? "row-improved" : row.id === "baseline" ? "row-baseline" : "";
      const selectedAlpha = Number(report.dev_selection.selected.color_alpha);
      const kind = row.id === "improved"
        ? "Final system"
        : row.id === "baseline"
          ? "Baseline"
          : row.id === "colour_rerank" && row.color_alpha !== selectedAlpha
            ? "Tested · not selected"
            : "Ablation";
      const colourClass = row.id === "colour_rerank" && row.color_alpha !== selectedAlpha ? " is-rejected" : row.color_alpha > 0 ? " on" : "";
      const colour = row.color_alpha > 0
        ? `<span class="mini-pill${colourClass}">${Math.round(row.color_alpha * 100)}%</span>`
        : '<span class="mini-pill">Off</span>';
      const flip = row.flip_tta ? '<span class="mini-pill on">On</span>' : '<span class="mini-pill">Off</span>';
      const latency = row.latency_ms.encode + row.latency_ms.search;
      const rowName = row.id === "improved"
        ? (report.improved_label || row.name)
        : row.id === "baseline"
          ? row.name
          : row.short_name;
      return `
        <tr class="${rowClass}">
          <td class="config-name">${esc(rowName)}<small>${kind}</small></td>
          <td>${esc(row.model_label)}</td>
          <td>${flip}</td>
          ${showColour ? `<td>${colour}</td>` : ""}
          ${cell(row, "precision_at_5")}
          ${cell(row, "map_at_5")}
          ${cell(row, "recall_at_5")}
          ${cell(row, "hit_rate_at_5")}
          <td class="num">${fmtMs(latency)} ms</td>
        </tr>`;
    }).join("");

    const ablationSection = `
      <section aria-labelledby="ablation-title">
        <div class="section-head">
          <p class="eyebrow eyebrow-tight"><span class="eyebrow-num">B</span> Ablation study</p>
          <h2 id="ablation-title">Every change has to earn its place.</h2>
        </div>
        <div class="data-card">
          <div class="data-card-head">
            <div>
              <h3>One change at a time, same ${fmtInt(report.dataset.test_queries)} test queries.</h3>
              <p>Bold accent values mark the best result in each column. Query time is a single-query CPU median (encode + retrieve) and is useful for comparing rows, not as a hardware benchmark.</p>
            </div>
            <div class="legend" aria-label="Table legend">
              <span><i></i>Improved / final</span>
              <span><i class="base"></i>Baseline</span>
            </div>
          </div>
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th scope="col">Configuration</th>
                  <th scope="col">Backbone</th>
                  <th scope="col">Flip TTA</th>
                  ${showColour ? '<th scope="col">Colour weight</th>' : ""}
                  <th scope="col" class="num">Precision@5</th>
                  <th scope="col" class="num">mAP@5</th>
                  <th scope="col" class="num">Recall@5</th>
                  <th scope="col" class="num">Hit rate@5</th>
                  <th scope="col" class="num">Query time</th>
                </tr>
              </thead>
              <tbody>${ablationRows}</tbody>
            </table>
          </div>
        </div>
      </section>`;

    const examples = (report.examples || []).slice(0, 2);
    const examplesSection = examples.length
      ? `
        <section aria-labelledby="examples-title">
          <div class="section-head">
            <p class="eyebrow eyebrow-tight"><span class="eyebrow-num">C</span> Where the lift comes from</p>
            <h2 id="examples-title">Same query. Different neighbours.</h2>
          </div>
          <div class="example-stack">${examples.map((example, index) => exampleCardHTML(example, index, report.improved_label)).join("")}</div>
        </section>`
      : "";

    const categoryRows = [...report.per_category]
      .sort((a, b) => b.queries - a.queries || a.article_type.localeCompare(b.article_type))
      .map((row) => {
        const d = row.delta_precision_at_5;
        const cls = d > 0.0001 ? "delta-up" : d < -0.0001 ? "delta-down" : "delta-flat";
        return `
          <tr>
            <td class="config-name">${esc(row.article_type)}<small>${plural(row.queries, "test query")}</small></td>
            <td class="num">${fmtPct1(row.baseline.precision_at_5)}</td>
            <td class="num">${fmtPct1(row.improved.precision_at_5)}</td>
            <td class="num ${cls}">${signedPts(d)} pts</td>
            <td class="num">${fmtPct1(row.baseline.map_at_5)}</td>
            <td class="num">${fmtPct1(row.improved.map_at_5)}</td>
          </tr>`;
      }).join("");

    const categorySection = `
      <section aria-labelledby="category-title">
        <div class="section-head">
          <p class="eyebrow eyebrow-tight"><span class="eyebrow-num">D</span> Category breakdown</p>
          <h2 id="category-title">Where it helps, and where it does not.</h2>
        </div>
        <div class="data-card">
          <div class="data-card-head">
            <div>
              <h3>Precision and mAP by article type.</h3>
              <p>Small categories carry fewer queries and are noisier, so read them as directional. The paired overall result is the headline.</p>
            </div>
          </div>
          <div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th scope="col">Article type</th>
                  <th scope="col" class="num">Baseline P@5</th>
                  <th scope="col" class="num">Improved P@5</th>
                  <th scope="col" class="num">Δ P@5</th>
                  <th scope="col" class="num">Baseline mAP@5</th>
                  <th scope="col" class="num">Improved mAP@5</th>
                </tr>
              </thead>
              <tbody>${categoryRows}</tbody>
            </table>
          </div>
        </div>
      </section>`;

    const selected = report.dev_selection.selected;
    const protocolSection = `
      <section aria-labelledby="protocol-title">
        <div class="section-head">
          <p class="eyebrow eyebrow-tight"><span class="eyebrow-num">E</span> How to read this</p>
          <h2 id="protocol-title">Three things to know.</h2>
        </div>
        <div class="protocol-grid">
          <article class="protocol-card">
            <p class="eyebrow"><span class="eyebrow-num">1</span> Metrics</p>
            <h3>What the numbers mean</h3>
            <ul>
              <li><strong>Precision@5</strong> — share of the five returned pieces with the same article type.</li>
              <li><strong>Recall@5</strong> — share of all same-type pieces in the archive that made the top five.</li>
              <li><strong>mAP@5</strong> — average precision over the top five; rewards putting relevant pieces higher.</li>
              <li><strong>Hit rate@5</strong> — share of queries with at least one same-type result.</li>
            </ul>
          </article>
          <article class="protocol-card">
            <p class="eyebrow"><span class="eyebrow-num">2</span> Protocol</p>
            <h3>Chosen on dev, reported once on test</h3>
            <p><strong>${fmtInt(report.dataset.dev_queries)} dev queries</strong> selected flip TTA = ${selected.flip_tta ? "on" : "off"} and colour weight = ${Math.round(selected.color_alpha * 100)}% from a grid of ${report.dev_selection.sweep.length} settings (two TTA settings × ${report.protocol.alphas_swept.length} colour weights).</p>
            ${selected.color_alpha === 0
              ? "<p><strong>Colour re-ranking did not survive the dev split.</strong> Every non-zero weight lowered Precision@5, so the final system leaves it off. It is still available as an optional switch in Search.</p>"
              : ""}
            <p><strong>${fmtInt(report.dataset.test_queries)} test queries</strong> were then evaluated once and never used for tuning. Intervals come from a paired bootstrap over queries (${fmtInt(report.protocol.bootstrap_resamples)} resamples).</p>
          </article>
          <article class="protocol-card">
            <p class="eyebrow"><span class="eyebrow-num">3</span> Caveats</p>
            <h3>Honest limits of this test</h3>
            <p><strong>Same article type is a proxy</strong>, not a human style judgement. A plain and a printed shirt both count as relevant; a visually similar top and T-shirt do not.</p>
            <p><strong>Timings are CPU-only</strong> on the machine that produced this report. Colour re-ranking, when switched on, only reorders the top ${report.protocol.candidates_for_rerank} visual candidates.</p>
          </article>
        </div>
      </section>`;

    els.benchmarkContent.innerHTML = [
      kpiPanel,
      `<section aria-labelledby="versus-title">
        <div class="section-head">
          <p class="eyebrow eyebrow-tight"><span class="eyebrow-num">A</span> Baseline vs improved</p>
          <h2 id="versus-title">From general CLIP to the <em>final</em> retriever.</h2>
        </div>
        ${versus}
      </section>`,
      ablationSection,
      examplesSection,
      categorySection,
      protocolSection,
    ].join("");
  }

  /* -------------------------------------------------------------- bootstrap */

  function init() {
    els.headerCount = $("#header-count");
    els.queryPanel = $("#query-panel");
    els.resultsArea = $("#results-area");
    els.workspace = $(".workspace");
    els.fileInput = $("#file-input");
    els.toast = $("#toast");
    els.benchmarkContent = $("#benchmark-content");

    emptyQueryHTML = els.queryPanel.innerHTML;
    emptyResultsHTML = els.resultsArea.innerHTML;

    bindNav();
    bindFileAndDrop();

    // Delegated events for content that gets re-rendered.
    els.resultsArea.addEventListener("click", (event) => {
      const sampleButton = event.target.closest("[data-sample-id]");
      if (sampleButton) {
        const id = Number(sampleButton.dataset.sampleId);
        selectSample(state.samples.find((sample) => sample.id === id));
        return;
      }
      if (event.target.closest("[data-retry-search]")) {
        runSearch();
        return;
      }
      if (event.target.closest("[data-retry-bootstrap]")) {
        loadBootstrap();
      }
    });
    els.benchmarkContent.addEventListener("click", (event) => {
      if (event.target.closest("[data-benchmark-retry]")) loadBenchmarkView();
    });

    setView(viewFromHash(), { scroll: false });
    loadBootstrap();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
