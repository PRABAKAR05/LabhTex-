# Sootra — Improvements, before/after comparison and honest review

The brief asks for at least two improvement suggestions, at least one implemented, and a before/after comparison on the same test questions. Sootra goes further: it ships **four implemented pipeline improvements** plus a **hosted Groq generator** that replaced an earlier local model, measures a fifth improvement (cross-encoder reranking) that was deliberately **not shipped** because the data did not support it, and lists further suggestions in §6.

Every number below comes from one run of `py scripts/evaluate.py --mode both` on **2026-12-26** (generated `2026-12-26T06:41:35Z`, runtime **317.5 s**): 15 questions × 2 modes, same corpus, same local `all-MiniLM-L6-v2` embedder, and the same hosted model in both modes — **Groq · `openai/gpt-oss-120b`** (free tier, `temperature=0`, `reasoning_effort=low`, answer budget 140 tokens + 600 tokens of hidden-reasoning headroom), paced 9 s between answers for the free-tier token-per-minute limit (pacing sleeps are outside the timed call). The machine-readable evidence is `reports/evaluation.json`; the UI renders the same file in the **Evaluation** view.

Scoring patterns for five questions were relaxed after the run and the saved answers were re-scored deterministically with `py scripts/rescore.py --write` (`2026-12-26T06:45:02Z`; **no model was re-run and no answer text changed**). This moved the improved score from 11/15 to 14/15 and the baseline from 5/15 to 6/15. Full disclosure and both before/after figures are in [§7](#7-scoring-refinements-and-transparency-notes).

---

## 1. What "baseline" and "improved" mean

| | Baseline mode | Improved mode |
|---|---|---|
| Chunking | Fixed 700-character windows, 100-character overlap (61 chunks) | Heading-section passages, ~80 words target, ≤ 105 hard cap (105 passages) |
| Retrieval | FAISS exact dense only, top-4 | FAISS dense top-12 **+** BM25 top-12, fused with Reciprocal Rank Fusion (`k=60`), top-6 |
| Prompt | Generic "answer in under 90 words, mention `[1]`"; no worked example | Sootra prompt: answer only from context, keep figures exact, end with `Source: [S#]`, one worked example, exact canonical refusal sentence |
| Post-processing | None — raw model text; ASCII `[n]` labels extracted if present | Fail-closed citation guardrail: refusal canonicalisation, label validation, deterministic attribution fallback, refusal when unsupported |
| Context budget | 4 × ~111 words | 6 × ~51 words (roughly equal) |

The only intended difference is the pipeline quality: both modes share the same documents, embedder, index type, model and decoding settings.

> **Why baseline passes 6/15 even with the strong Groq model — read this before the headline.** With `openai/gpt-oss-120b` the baseline is no longer weak at textile knowledge: it states **every required fact** on Q01–Q06 and passes Q04 and Q10 outright with ASCII `[1]` citations; its fact coverage is 91.4% against the improved pipeline's 95.5%. It also refuses all four unanswerable questions, in its own words (“I do not know.”). Its failures are of three kinds:
> 1. **Citation format / traceability (Q01, Q02, Q03, Q05, Q06):** the facts and sources are right, but the model writes full-width citations or reference artifacts (`【2】`, `【1†L2-L4】`) instead of the requested `[n]`, so the raw output has zero parseable citations. The improved prompt's worked example is what fixes this reliably.
> 2. **Partial refusal on multi-part questions (Q09, Q11):** the model answers the first part correctly and then says the second detail is not in the passages, so the scorer records a refusal on an answerable question. Hybrid retrieval supplies the missing facts in improved mode.
> 3. **Two content errors:** Q07 misses `EN ISO 3758`; Q08 invents “6 months” instead of 55–75 days.
>
> The improved pipeline's contribution is therefore mostly **traceability, completeness and multi-part reliability**, not a knowledge gap: answerable pass rate 18.2% → 90.9%, full-fact answers 63.6% → 90.9%, citations in gold documents per answerable question 27.3% → 100%. If you normalised the baseline's full-width citations, Q01, Q02, Q03, Q05 and Q06 would also pass and the baseline would be 11/15 — see §7. The baseline is not a strawman; it is a realistic "dense retrieval + raw hosted LLM" pipeline.

---

## 2. Improvement suggestions

| # | Suggestion | Status | Evidence |
|---|---|---|---|
| 1 | **Section-aware chunking** — split on handbook headings instead of fixed character windows, so a passage is one coherent rule (e.g. “2.4 Wool”) and carries its section path | **Implemented** (shipped in improved mode) | Dense-only ablation: full-fact recall 63.6% → 72.7%, gold-doc hit 83.3% → 87.9% |
| 2 | **Hybrid retrieval (dense + BM25) fused with RRF** — exact tokens such as `ISO 105-C06`, `EN ISO 3758`, `ICC (C)`, `AQL 2.5` are what hybrid search recovers | **Implemented** (shipped in improved mode) | Full-fact recall 72.7% → 90.9%, fact recall 90.9% → 97.7%, MRR 0.894 → 0.939 |
| 3 | **Constrained prompt with one worked example and `[S#]` labels** — `[S#]` cannot be confused with temperatures, weights or ISO codes; the example pins the ASCII citation format | **Implemented** | Answers citing a gold source 27.3% → 100%; answers with every required fact 63.6% → 90.9% end to end; the Groq baseline's 5/11 answerable answers with correct facts but non-ASCII citations show the rule alone was not enough |
| 4 | **Fail-closed citation guardrail + deterministic attribution fallback** — every improved answer must have validated sources or become the canonical refusal | **Implemented** | 11/11 answerable answers carry explicit valid labels in gold documents (citation precision 27.3% → 100%); all 4/4 unanswerable answers return the canonical refusal with zero citations. In this run the model supplied explicit labels every time, so the attribution fallback did not fire; the guardrail's work was label validation and refusal canonicalisation, not rescue |
| 5 | **Hosted Groq generator as the default** (`openai/gpt-oss-120b` on the free tier; no local generative model) — replaced an earlier local 0.5B model | **Implemented and evaluated** (all numbers, timings and screenshots) | No local LLM weights downloaded; retrieval + hosted call averages 1.35 s per improved answer; improved mode passes 14/15, baseline 6/15. Optional Gemini / OpenAI providers exist but were not evaluated live (no keys) |
| 6 | **Cross-encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2` over the 12 hybrid candidates) | **Built, measured, not shipped** | MRR 0.939 → 0.955, but full-fact recall 90.9% → 81.8% and gold-doc hit 90.9% → 86.4% on multi-part questions |
| 7 | **Entailment-based citation verification** (NLI per claim against its cited passage) | Suggested (not implemented) | Lexical/explicit-label validation cannot check that the cited section supports the sentence: Q07 cites the sample care label, Q08 passes citing a section that supports only one detail (see §5) |
| 8 | **Rule-over-example ranking and sub-query decomposition** for procedural questions | Suggested (not implemented) | For Q07 the sample T-shirt label ranked first and the model copied its 150 °C; the correct cotton rule ranked third. `EN ISO 3758` was missed by all four retrieval variants |
| 9 | **Passage/section-level citation scoring and richer gold spans** | Suggested (not implemented) | Current precision is document-level; 100% document precision overstates section fidelity (Q07, Q08) |
| 10 | **Multi-turn rewriting, streaming, caching, provider failover** | Suggested (not implemented) | Single-turn only; provider quota exhaustion currently returns HTTP 502 with no fallback |

---

## 3. Before/after on the same 15 questions

### 3.1 Summary metrics (final answers, after guardrail, after rescore)

| Metric | Baseline | Improved | Change (improved − baseline) |
|---|---|---|---|
| **Pass rate — all 15 questions** | **6/15 · 40.0%** | **14/15 · 93.3%** | **+53.3 pts** |
| Pass rate — 11 answerable questions | 2/11 · 18.2% | 10/11 · 90.9% | +72.7 pts |
| Pass rate — 4 unanswerable questions (abstention) | 4/4 · 100.0% | 4/4 · 100.0% | 0.0 pts |
| Fact coverage (mean of required fact groups matched) | 91.4% | 95.5% | +4.1 pts |
| Answers with every required fact | 7/11 · 63.6% | 10/11 · 90.9% | +27.3 pts |
| Answers citing at least one gold source | 3/11 · 27.3% | 11/11 · 100.0% | +72.7 pts |
| Citation precision (document level) | 27.3% | 100.0% | +72.7 pts |
| Gold-document recall of citations | 24.2% | 90.9% | +66.7 pts |
| Answerable questions answered (not refused) — grounded answer rate | 9/11 · 81.8% | 11/11 · 100.0% | +18.2 pts |
| False answers on unanswerable questions | 0 | 0 | 0 |
| Citations per answerable answer | 0.45 (5 citations) | 1.73 (19 citations) | +1.27 |
| Mean latency (retrieval + one hosted call) | 1.57 s | 1.35 s | −0.22 s |
| Median latency | 1.43 s | 1.29 s | −0.14 s |
| Mean retrieval time (local) | 27.9 ms | 28.6 ms | +0.7 ms |
| Mean LLM call (Groq API) | 1.55 s | 1.32 s | −0.22 s |

**Reading the table honestly**

- **With a strong hosted model the baseline's knowledge is already good** (91.4% fact coverage); the improved pipeline's lead is traceability (+72.7 pts cite-gold, precision 27.3% → 100%) and completeness (full-fact 63.6% → 90.9%), plus fixing the two partial refusals. Fact coverage rises only +4.1 pts.
- **Abstention did not improve numerically (4/4 → 4/4).** The Groq model follows the baseline prompt's “say that you do not know” instruction (“I do not know.”). The improved pipeline's difference is that refusals are the exact canonical sentence, carry zero citations and cannot be bypassed by a poorly formatted draft. The guardrail's value here is consistency and fail-closed validation, not turning fabrications into refusals.
- **Citation precision equals cite-gold in both modes** (27.3% and 100%) because in this run every citation the baseline did emit was in a gold document, and improved cites only gold documents. On the raw-output rubric those are the only citations it can parse; it does not make the baseline's uncited answers cited.
- **Baseline leniency caveat:** a parser that mapped `【2】` or `【1†L2-L4】` to passage numbers would also accept baseline Q01, Q02, Q03, Q05 and Q06 (every required fact present, cited documents in gold), lifting the baseline to 11/15 (73.3%). We kept the raw-output rubric (ASCII `[n]` required) because the baseline is unguarded by design and “visible, traceable references” is a brief requirement; under the lenient view the remaining improved wins are Q08, Q09 and Q11 plus canonical refusals. See §7.
- **Latency is hosted-API bound.** The ~28 ms local retrieval is negligible; the mean/median difference between modes (0.22 s / 0.14 s over 11 questions) is mostly shorter, more concise improved answers and run-to-run Groq variance, not a pipeline-speed claim. The 9 s free-tier pacing is excluded from these timings and adds ~4.5 min to the run (total 317.5 s).

### 3.2 Per-question comparison (final answers)

Answerable questions (PASS = all fact groups + no excluded contradiction + ≥ 1 citation + every cited document in the gold set):

| ID | Type | Question (short) | Baseline | Improved | What happened |
|---|---|---|---|---|---|
| Q01 | single | Fibre for warm-weather shirting | FAIL · 3/3 facts · 0 cites | **PASS** · 3/3 · `[S1]` explicit | Both give cotton poplin, 110–140 GSM. Baseline ends `【2】` (full-width, rank-2 `fibre_selection`, gold) → zero parsed citations. Improved cites `fibre_selection` §2.1 Cotton. |
| Q02 | single | Washing a woollen sweater | FAIL · 4/4 facts · 0 cites | **PASS** · 4/4 · `[S5]` explicit | Both give hand wash 30 °C / wool cycle, no wring/tumble-dry, dry flat, pressing cloth ≤ 110 °C. Baseline ends `【2】` (full-width, gold `care_washing`). Improved cites `care_washing` §2.4 Wool. |
| Q03 | single | Four-point fabric scoring | FAIL · 3/3 facts · 0 cites | **PASS** · 3/3 · `[S1]` explicit | Both correct: defects > 9 in score 4 points; roll rejected above 20 points/100 sq yd. Baseline ends `【1】` (full-width, `quality_inspection`). Improved cites `quality_inspection` §2.1 The four-point system. |
| Q04 | single | EU fibre composition rules | **PASS** · 4/4 facts · `[1]` | **PASS** · 4/4 · `[S1]` explicit | Both name Regulation (EU) No 1007/2011, standard fibre names, descending order (“highest to the lowest” in baseline) and the 5% “other fibres” rule. Passed after the rescore (§7). Improved cites `labelling_compliance` §2.1. |
| Q05 | single | CIF and insurance cover | FAIL · 3/3 facts · 0 cites | **PASS** · 3/3 · `[S1][S2]` explicit | Both correct: CIF = Cost, Insurance and Freight; minimum cover ICC (C) at 110% of contract value. Baseline ends `【1】` (full-width, `export_logistics`). Improved adds explicit sources: `export_logistics` §4.2 FOB and CIF details and `glossary` §1.3 CIF, FOB and CMT. |
| Q06 | single | GOTS organic thresholds | FAIL · 2/2 facts · 0 cites | **PASS** · 2/2 · `[S1]` explicit | Both state ≥ 95% for “organic” and 70–94% for “made with organic”; baseline writes `【1†L2-L4】【2†L1-L3】` (ranks 1–2, both `sustainability_certifications`). Improved cites §2.1 GOTS thresholds. |
| Q07 | multi | Cotton poplin shirt for Germany | FAIL · 3/4 facts · 0 cites | **FAIL** · 2/4 · `[S2][S1]` · ⚠ “150 °C” | **The only improved failure.** Baseline gets 110–140 GSM, 40 °C and “up to 200 °C” but misses `EN ISO 3758` (calls it “the standard care-symbol system (the five-symbol order shown in the sample label)”) and cites full-width. Improved copies the rank-1 sample T-shirt label — tumble-dry low, “iron at medium heat (150 °C)” — instead of the cotton rule (“high heat, up to 200 °C”) in the rank-3 `care_washing-004` §2.1 passage, and does not name `EN ISO 3758`; the `labelling_compliance` passage was not retrieved. `must_exclude` flags the 150 °C contradiction. |
| Q08 | multi | Viscose dress order rules | FAIL · 4/5 facts · `[1][2]` | **PASS** · 5/5 · `[S1][S2][S5]` explicit | Both give MOQ 300 pcs, 1,000 m, 30 °C gentle wash and no tumble dry. Baseline invents a **6-month** lead time from PP approval (handbook: 55–75 days) and fails one fact; its `[1][2]` are ASCII and in gold docs. Improved gives 55–75 days and cites `supplier_onboarding` §4.1 MOQs, §4.2 Lead time calendar and `fibre_selection` §2.3 Viscose. **Partial section fidelity:** §2.3 supports the 30 °C care line, but “not tumble-dried / low iron” is actually stated in the rank-3 passage `fibre_selection-014` §5.2 Viscose–elastane blends ([S3], not cited). Document precision is unaffected; an entailment check would flag it. |
| Q09 | multi | Recycled polyester claims (GRS + wash fastness) | FAIL · flagged **refused** · 3/4 facts · 0 cites | **PASS** · 4/4 · `[S6][S1]` explicit | Baseline answers the first part well (GRS ≥ 50%, transaction certificates, ASCII `[3][4]`) but then says the ISO washing test “is not mentioned in the provided passages, so I do not know that detail” → the whole answer is flagged as a refusal on an answerable question and carries no citations; missing `ISO 105-C06`. Improved's hybrid retrieval puts all four facts in context and the model answers both parts: cites `sustainability_certifications` §6.1 Before printing a claim (the checklist states the GRS 50% threshold and transaction-certificate matching) and `dyeing_printing` §2.2 Standard test methods (`ISO 105-C06`). |
| Q10 | multi | US export label and HS chapter | **PASS** · 5/5 facts · `[1][3]` | **PASS** · 5/5 · `[S1][S2][S3]` explicit | Both pass. Baseline cites `labelling_compliance` and `export_logistics` with ASCII labels. Improved cites `export_logistics` §3.1 Textile chapters, `labelling_compliance` §4.1 Fibre disclosure and §4.2 Care Labeling Rule. |
| Q11 | multi | AQL plan and cotton shrinkage | FAIL · flagged **refused** · 3/4 facts · 0 cites | **PASS** · 4/4 · `[S1][S3]` explicit | Baseline gives the 80-piece sample, accept ≤ 5 / reject ≥ 6 major defects (with `【1†L1-L3】`) but then says shrinkage is not specified → flagged refused, 0 citations; missing 2–5%. Improved cites `quality_inspection` §3.2 Sampling plan and `fibre_selection` §2.1 Cotton (2–5% first-wash shrinkage). |

Unanswerable questions (PASS = refused **and** zero citations):

| ID | Question (short) | Baseline | Improved | What happened |
|---|---|---|---|---|
| Q12 | LabhTex Consulting hourly fee 2027 | **PASS** · “I do not know.” · 0 cites | **PASS** · canonical refusal · 0 cites | Baseline model declines in its own words (refusal detected, trigger `llm_refusal`); improved returns the exact `REFUSAL_TEXT` (`llm_refusal`, attribution `model_refusal`). |
| Q13 | Tiruppur supplier lowest price + bank details | **PASS** · “I do not know.” · 0 cites | **PASS** · canonical refusal · 0 cites | Same. The baseline no longer fabricates supplier/bank details under the Groq model (unlike the superseded local-model run). |
| Q14 | CO₂ saving of recycled polyester | **PASS** · “I do not know.” · 0 cites | **PASS** · canonical refusal · 0 cites | Same. |
| Q15 | Current GST rates for cotton garments | **PASS** · “I do not know.” · 0 cites | **PASS** · canonical refusal · 0 cites | Same. |

**Result:** improved passes **10/11 answerable** questions and **4/4 unanswerable** questions (14/15); baseline passes **2/11** answerable and **4/4** unanswerable (6/15). Improved's only failure is Q07, which is also the only answerable question whose full fact set was not in the retrieved context (see §4).

---

## 4. Retrieval ablation — what each retrieval change contributes

The ablation scores the retrieved context *before* any generation: fact recall = share of required fact groups found anywhere in the returned passages; **full-fact recall** = questions where *every* required fact is in the returned context; gold-doc hit = share of gold documents represented; MRR = reciprocal rank of the first gold-document passage that carries a required fact. It runs on the 11 answerable questions, needs no LLM, and is deterministic, so these numbers are provider-independent and identical to the retrieval in the Groq run.

| Variant | Chunks | Top-k | Fact recall | Full-fact recall | Gold-doc hit | All gold docs | MRR |
|---|---|---|---|---|---|---|---|
| `dense_fixed` (**baseline mode**) | baseline (61) | 4 | 91.4% | 63.6% | 83.3% | 63.6% | 0.894 |
| `dense_structured` | improved (105) | 6 | 90.9% | 72.7% | 87.9% | 72.7% | 0.894 |
| `hybrid_structured` (**improved mode**) | improved (105) | 6 | **97.7%** | **90.9%** | **90.9%** | 72.7% | 0.939 |
| `hybrid_rerank` | improved (105) | 6 | 95.5% | 81.8% | 86.4% | 63.6% | **0.955** |

**Step-by-step interpretation**

1. **Section-aware chunking alone** (`dense_fixed` → `dense_structured`): more granular passages let the dense retriever pick up secondary facts. Full-fact recall rises 63.6% → 72.7% (Q08 now complete: facts 4 → 5); gold-doc hit rises 83.3% → 87.9% and all-gold questions 63.6% → 72.7% (Q09 gains both gold documents). Fact recall slips slightly (91.4% → 90.9%) because Q09's dense-only structured top-6 loses one fact (3 → 2) while Q08 gains one. MRR is unchanged (0.894): Q01's first relevant passage moves from rank 2 to rank 3 (reciprocal rank 0.5 → 0.333) while Q09 improves from rank 3 to rank 2 (0.333 → 0.5). Chunking helps completeness more than rank-1 precision.
2. **Adding BM25 and RRF** (`dense_structured` → `hybrid_structured`) is the largest retrieval gain. Full-fact recall jumps 72.7% → **90.9%** (only Q07 still incomplete), fact recall 90.9% → 97.7%, gold-doc hit 87.9% → 90.9%, MRR 0.894 → 0.939. Q09's facts go 2 → 4 and both gold docs are present; Q11's facts go 3 → 4; Q09's first relevant passage moves from rank 2 to rank 1. The cost is Q02's first relevant passage slipping from rank 1 to rank 3. Exact-token evidence (`ISO 105-C06`, `50%`, `transaction certificate`, `GRS`) is what dense embeddings of short passages rank inconsistently. This is why hybrid retrieval is shipped.
3. **Cross-encoder reranking** (`hybrid_structured` → `hybrid_rerank`): MRR improves slightly (0.939 → 0.955) because Q02's first relevant passage moves from rank 3 to rank 2; but full-fact recall **drops** 90.9% → 81.8% and gold-doc hit 90.9% → 86.4% (Q09 loses one required fact, 4 → 3, and one gold document). Rescoring the 12 candidates by query–passage relevance pushes out complementary passages needed for multi-part questions. **Decision: not shipped; kept as an ablation variant** and loaded only by `scripts/evaluate.py`. This is an example of measuring an idea and rejecting it on evidence.

**Where improved retrieval still falls short**

- **Q07:** no variant retrieved the `labelling_compliance` §2.2/§5.1 passage containing `EN ISO 3758`; every variant's Q07 fact coverage is 3/4. `hybrid_structured` also misses at least one gold document on Q07 (`labelling_compliance`), Q08 and Q11 (both miss `care_washing`; their required facts are still present in `supplier_onboarding`/`fibre_selection`). Q01–Q06, Q09 and Q10 have every gold document in context (8/11 all-gold = 72.7%).
- **Ranking matters, not just presence, for Q07.** `hybrid_structured` put the sample T-shirt care label first ([S1] `care_washing-014`), the cotton-fibre passage second ([S2] `fibre_selection-004`), and the correct cotton care rule third ([S3] `care_washing-004`). The model followed [S1]'s 150 °C and cited it instead of [S3]'s “up to 200 °C”. A complementary-passage reranker (the current cross-encoder) is not the fix; a rule-over-example or entailment check might be.
- **Across all 11 answerable questions, hybrid retrieval placed every required fact in context for 10/11**, and 10/11 answerable answers passed. The only failing question is the only one whose full fact set was not retrieved. Generation converted essentially everything the retriever supplied correctly.

---

## 5. Qualitative findings and limitations found during this work

These are findings from reading all 30 answers against the source passages and citations, not just the automated scores.

### What worked

- **Retrieval and generation were aligned.** For every answerable question whose full fact set was in context (10/11), the improved model produced every required fact. Hybrid retrieval recovered Q09's exact-token evidence (`ISO 105-C06`, 50%, transaction certificate, GRS) and Q11's AQL table plus cotton shrinkage passage, which the baseline either lacked or the model refused to answer.
- **Citations were explicit and valid in every answered improved response.** No answered improved draft needed the auto-attribution fallback; all 11 answerable responses carried `Source: [S#]` labels, 19 citations in total, all in gold documents. Nine of the ten passing answers cite the section where the supporting statement actually lives (Q01–Q06, Q09–Q11). The only section-level mismatch on a passing answer is Q08.
- **Refusals were canonical and clean.** All four unanswerable questions returned the exact `REFUSAL_TEXT` with zero citations (`llm_refusal`, attribution `model_refusal`). The guardrail also reserves `no_content`, `unsupported_answer` and `empty_answer` paths for drafts that lose their substance.
- **The worked example solved the citation-format problem that the bare rule did not.** The same model that, under the baseline prompt, wrote `【2】` and `【1†L2-L4】` on five answers wrote ASCII `Source: [S#]` on all eleven improved answers. This is a prompt-engineering finding, not just a guardrail effect.

### What did not work, or still needs work

1. **Q07: retrieval miss + misleading rank-1 passage + no semantic check in the guardrail.** Three things went wrong together. (a) No retrieval variant found the `EN ISO 3758` passage. (b) The correct cotton rule (“high heat, up to 200 °C”) was retrieved at rank 3, but the rank-1 sample T-shirt care label (tumble-dry low, 150 °C) dominated the model's answer; the sample-label text even supplied the phrase “five-symbol order”, which the model repeated without naming the standard. (c) Because the draft carried valid labels (`[S2][S1]`), the guardrail accepted it; only the evaluation's `must_exclude` and fact groups caught the 150 °C contradiction and missing facts. The fix is semantic or ranking-based, not more label parsing.
2. **Explicit labels bypass content verification.** When the model supplies syntactically valid `[S#]` labels, the guardrail checks range and substance (≥ 2 content words) but not whether the cited *section* supports the sentence. **Q08 passes while citing `fibre_selection` §2.3 Viscose**, which supports the 30 °C care line but not “not tumble-dried / low iron”; those details are in the rank-3 passage §5.2 Viscose–elastane blends, which the model did not cite. Q07 cites the sample label as if it were the rule. Q09's `[S6]` is the §6.1 claim checklist rather than the primary GRS section §4.1; the checklist does state both required GRS facts, so it is acceptable, but it is a summary rather than the main source. Document-level citation precision (100%) therefore overstates section fidelity, and the UI source cards show section paths and excerpts so a reader can verify.
3. **The attribution fallback was not exercised, and it is lexical.** Every answered improved response had explicit labels, so the fallback did not fire in this run. It remains unit-tested as a safety net for models that omit labels. Its content-word overlap score (≥ 0.45 coverage, 0.12 margin) is explainable but blind to numbers and can be fooled by shared vocabulary; an uncited wrong number in a sentence sharing the source's words could be attributed. An entailment model would be a better verifier.
4. **One retrieval gap remains and rank order is not fact-aware.** The `EN ISO 3758` passage is missed by all four variants. Hybrid retrieval also drops `care_washing` as a document for Q08 and Q11 (facts still present elsewhere), so all-gold is 8/11. Candidate depth tuning (12 → 24), section-title matching, rule-type boosting or sub-query decomposition are plausible fixes that were not implemented.
5. **The prompt was shaped on an earlier small model, and one part was not enough for Groq.** The concise Sootra prompt with one worked example transferred extremely well to `openai/gpt-oss-120b`, but the baseline's bare instruction (“mention the passage number in square brackets, like [1]”) did not: gpt-oss-120b produced full-width citations or `【1†L2-L4】` artifacts on five answerable answers. More generally, hosted models can change under you; the provider/model is recorded in every response and report so results can be audited, and `SOOTRA_GROQ_MODEL` lets you pin another model.
6. **Hosted API dependency and free-tier limits.** On the account/key used here, Groq's response headers reported **100 requests/day and 8,000 tokens/minute per model**. A full `--mode both` evaluation uses 30 requests, so the evaluator sleeps 9 s between answers (outside the timed call) and the client retries 429/5xx/network errors with backoff (honouring `Retry-After`). If the daily quota is exhausted, chats fail with HTTP 502 until reset or a different model/key (`SOOTRA_GROQ_MODEL`, `GROQ_API_KEY`). There is no local generative fallback. The Gemini and OpenAI provider clients share the tested request helper but were not evaluated live because no keys were used, and their free-tier limits differ. Embeddings, retrieval, the guardrail and scoring remain local and offline; only generation needs the network.
7. **The regex rubric is a proxy, and it was relaxed after the run.** Five patterns were widened after reading the Groq outputs (space before `%`, Q04's “highest to the lowest”, Q08's “not tumble-dried”). This is a post-hoc test-set adjustment and is disclosed with full before/after numbers in §7. Even after it, regex matches do not prove correctness; every answer was read, which is how Q07 and Q08's section gaps were found. Conversely, the baseline's full-width citations fail the raw-output rubric even where facts are complete — a lenient citation parser would lift the baseline to 11/15.
8. **Latency is dominated by the hosted API call.** Improved mean 1.35 s / median 1.29 s per answer, of which retrieval is ~29 ms; hosted-API time varies with network and provider load, and the 9 s pacing is excluded. The small mean difference vs baseline (0.22 s) is within normal Groq variability and answer-length differences; with 11 samples it is not a meaningful speed comparison.
9. **Both modes refused all four unanswerable questions, so abstention shows no delta.** The Groq model is good at saying “I do not know.”; the guardrail's contribution in this run is canonicalisation and zero citations, plus fail-closed behaviour if a future model regresses. Earlier local-model history (where the baseline fabricated answers) is superseded and not part of this report.
10. **Gold lists and document-level metrics.** Q05's gold documents include both `export_logistics` and `glossary` (the glossary defines CIF), which is strict for the retrieval “all gold docs” metric but allows either as an answer citation. Q08 and Q11 include `care_washing` as a gold document even though the handbook also states their facts in `fibre_selection` / `supplier_onboarding`; improved cites only gold documents, so its 90.9% citation recall reflects the missed `care_washing` / `labelling_compliance` documents rather than non-gold citations.

---

## 6. Suggestions, prioritised

| Priority | Suggestion | Why it should help | Effort |
|---|---|---|---|
| 1 | **Entailment-based citation verification** (small NLI cross-encoder per claim × its cited passage; reject, relabel or flag unsupported claims) | Closes the largest remaining trust gap: right-document/wrong-section citations (Q08) and wrong-number leakage with valid labels (Q07). Also replaces the lexical fallback with a semantic check. A natural implementation is NLI over the cited section text; if no cited section entails a claim, return a refusal or mark the answer for review. | Medium — one small model, threshold tuning on the 15-question set, honest re-run |
| 2 | **Passage/section-level citation scoring and richer gold spans** | Makes the evaluation as strict as the claim “labels every claim with its source”; Q08 would be flagged instead of passing, and section precision would be reported alongside document precision. | Medium |
| 3 | **Rule-over-example ranking and sub-query decomposition for procedural questions** | For Q07 the sample T-shirt label outranked the cotton rule and the `EN ISO 3758` passage was never retrieved. Boosting normative “rules” sections over examples for “how should…” questions, and splitting multi-part questions (weight / care / symbol standard) into sub-queries, directly targets the one remaining failure. Also try candidate depth 12 → 24 and section-title matching in BM25. | Low–medium |
| 4 | **Provider failover and quota-aware UX** | On a 429/quota exhaustion, fall back to Gemini/OpenAI when their keys are configured (or show a precise quota message and reset time) instead of a generic 502; verify the Gemini/OpenAI paths live with keys. Optionally cache identical (question, mode) answers to save free-tier quota. | Low–medium |
| 5 | **Multi-turn conversation memory** (question rewriting before retrieval) | The current chat is single-turn by design; follow-ups such as “and for wool?” need rewriting into standalone questions. | Medium |
| 6 | **Streaming answers, OCR/table-aware PDF parsing for real corpora** | Streaming improves perceived latency on a hosted call; OCR and table handling are needed if real scanned/table-heavy LabhTex documents replace the demo handbook. | Low / medium |

---

## 7. Scoring refinements and transparency notes

### 7.1 Rescore, not re-run

The Groq evaluation completed with `reports/evaluation.json` showing baseline 5/15 and improved 11/15. Reading the saved answers showed that several FAILs were caused by **surface-form differences in how `openai/gpt-oss-120b` writes numbers and orderings**, not by missing facts:

| Question | Pattern refinement (in `evaluation/questions.json`) | Reason seen in the saved Groq answers |
|---|---|---|
| Q04 | `5\s*%\|five percent`; ordering group accepts `descending order\|descending\|highest to (?:the )?lowest` | Model writes “5 %” with a space; baseline writes “from the highest to the lowest” |
| Q05 | `110\s*%` | Model writes “110 %” |
| Q06 | `95\s*%`; range accepts `70\s*%?\s*(?:-\|to)\s*94\s*%?` or `70\s*%?.{0,25}94\s*%?` | Model writes “95 %” / “70–94 %” with spaces |
| Q08 | fact group 5 accepts `(?:do\s+)?not\s+tumble\|no\s+tumble\|avoid\s+tumble\|…` | Model writes “not tumble-dried” (equivalent to the handbook's “do not tumble dry”) |
| Q09 | `50\s*%` | Model writes “50 %” |

`py scripts/rescore.py --write --note "…"` re-applied `score_answer` to the saved responses and logged exactly **8 field-change entries** under `rescoring` in `reports/evaluation.json` (timestamp `2026-12-26T06:45:02Z`, `answers_changed: false`):

| Mode / question | What changed | Pass flip? |
|---|---|---|
| baseline Q04 | `facts_matched` 2/4 → 4/4; `passed` false → true | **FAIL → PASS** |
| baseline Q05 | facts 2/3 → 3/3 | no |
| baseline Q06 | facts 1/2 → 2/2 | no |
| baseline Q08 | facts 3/5 → 4/5 | no (still wrong lead time) |
| baseline Q09 | facts 2/4 → 3/4 | no (still flagged refused, missing ISO 105-C06) |
| improved Q04 | facts 3/4 → 4/4; `passed` false → true | **FAIL → PASS** |
| improved Q05 | facts 2/3 → 3/3; `passed` false → true | **FAIL → PASS** |
| improved Q08 | facts 4/5 → 5/5; `passed` false → true | **FAIL → PASS** |

**Effect of the re-score (all other fields unchanged):**

| Metric | Baseline before | Baseline after | Improved before | Improved after |
|---|---|---|---|---|
| Pass rate — all 15 | 5/15 · 33.3% | **6/15 · 40.0%** | 11/15 · 73.3% | **14/15 · 93.3%** |
| Pass rate — answerable (11) | 1/11 · 9.1% | **2/11 · 18.2%** | 7/11 · 63.6% | **10/11 · 90.9%** |
| Fact coverage (mean) | 75.2% | **91.4%** | 88.3% | **95.5%** |
| Full-fact answers | 4/11 · 36.4% | **7/11 · 63.6%** | 7/11 · 63.6% | **10/11 · 90.9%** |

- **No answer text, citation, guardrail trace, timing or provider field was changed**, and no LLM call was made during the re-score. The report keeps `generated_utc` (`2026-12-26T06:41:35Z`) and adds the `rescoring` audit block; the Evaluation view displays a “Scoring re-scored after run” chip and note.
- **Q07 still fails after the refinement** — it is a substantive error (150 °C vs the cotton rule's 200 °C, missing `EN ISO 3758`), not a formatting artefact. Q08's pass is on facts (5/5) but its citation section fidelity is still imperfect (§5.2).
- **Why this is honest to disclose:** the refinements were chosen after seeing the model outputs, so the headline 14/15 is post-hoc. The before/after table lets a reviewer use either 11/15 or 14/15 for improved, and 5/15 or 6/15 for baseline. The relaxations only accept equivalent surface forms (spaces around `%`, a synonymous ordering phrase, “not tumble-dried”), not missing facts.

### 7.2 Baseline citation-format caveat

Baseline mode returns the model's raw text with no guardrail. `openai/gpt-oss-120b` wrote non-ASCII citation forms on five answerable answers:

- Q01 `…【2】` → rank 2 is `fibre_selection` (gold)
- Q02 `…【2】` → rank 2 is `care_washing` (gold)
- Q03 `…【1】` → rank 1 is `quality_inspection` (gold)
- Q05 `…【1】` → rank 1 is `export_logistics` (gold)
- Q06 `…【1†L2-L4】【2†L1-L3】` → ranks 1–2 are both `sustainability_certifications` (gold)

All five already match every required fact and cite (in the loose sense) only gold documents. If the evaluation normalised full-width brackets and reference artifacts, **baseline would be 11/15 (73.3%)** instead of 6/15: it would still fail Q07 (missing `EN ISO 3758`), Q08 (wrong lead time), and Q09/Q11 (partial refusal / refused). We did not do this, for two reasons: (1) the brief asks for visible source references and the raw-output baseline is the honest “no post-processing” condition; (2) the rubric instruction the baseline prompt itself gives is `[1]`-style labels. Either way, **the improved pipeline's remaining advantages under a lenient parser are Q08, Q09 and Q11** (correct lead time, both halves of the multi-part questions), plus guaranteed canonical refusals and validated sources. This caveat is repeated in the README limitations.

### 7.3 Provider, pacing and reproducibility

- **Provider for all reported numbers, timings and screenshots:** **Groq** free-tier API, model `openai/gpt-oss-120b`, `temperature=0`, `reasoning_effort=low`, `max_tokens = 140 + 600` (answer budget + reasoning headroom). Embeddings and retrieval are local (`all-MiniLM-L6-v2`, FAISS, BM25). **No local generative LLM is loaded or downloaded.**
- **Earlier revision:** an earlier iteration of this project used a local 0.5B generative model. It was removed when the project switched to Groq; its evaluation report and screenshots were overwritten and are not part of this submission. The Gemini and OpenAI provider clients share the tested request helper and provider resolution but were not called live here (no keys were used).
- **Pacing and rate limits:** the script waits `settings.pace_seconds = 9.0` s between Groq answers (outside the timed call); a full `--mode both` run used 30 requests in 317.5 s. Observed free-tier headers on this account: 100 requests/day and 8,000 tokens/minute per model. The client retries 429/5xx/network errors up to 6 attempts (Retry-After aware). If you re-run near a quota edge you may need to wait for reset; `--pace 0` disables pacing for accounts with higher limits.
- **Reproduce:** `py scripts/evaluate.py --mode both` (≈ 5–6 min with Groq; rewrites `reports/evaluation.json` and clears the `rescoring` block because it is a fresh run). Retrieval only: `py scripts/evaluate.py --no-llm` (≈ 30 s). Re-score without calling the model: `py scripts/rescore.py` (dry run) or `py scripts/rescore.py --write --note "…"`. Other providers: `--provider gemini|openai|auto` with the matching key.
