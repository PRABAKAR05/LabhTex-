# Improvement note

This note records what was changed in the retriever, why, how the changes were chosen,
and what the before/after comparison shows. All numbers come from
[`reports/benchmark.json`](../reports/benchmark.json) and
[`reports/dev_sweep.json`](../reports/dev_sweep.json); regenerate them with
`python scripts/benchmark.py`.

## 1. Summary

**Baseline:** general OpenCLIP ViT-B/32 (LAION-2B, 512-d), single centre crop, exact
cosine top-5 from FAISS.

**Final system (FashionSigLIP + flip TTA):** Marqo-FashionSigLIP (768-d) with
query-side flip TTA (the original view and its horizontal mirror are averaged), using the same exact FAISS `IndexFlatIP` search and returning
the top 5.

| Held-out test split (699 queries) | Baseline | Final | Change |
|---|---:|---:|---:|
| Precision@5 | 79.3% | **81.1%** | **+1.7 pts (+2.2%)** |
| mAP@5 | 75.4% | **77.2%** | +1.7 pts (+2.3%) |
| Recall@5 | 11.2% | 11.3% | +0.1 pts (+0.8%) |
| Hit rate@5 | 95.9% | 97.1% | +1.3 pts |
| Query latency, CPU median | 235 ms | 1,221 ms | 5.2× slower |

95% paired-bootstrap confidence intervals for the lift: Precision@5 **+0.5 to +3.0 points**,
mAP@5 **+0.3 to +3.2 points**.

**One idea was tested and rejected.** Foreground colour re-ranking at 15% (and at every
other non-zero weight) lowered both Precision@5 and mAP@5 on the dev split. It is
implemented and available as an optional switch, but it is **off by default** and is not
part of the final system.

## 2. Improvements considered

| # | Idea | Why it might help | Cost | Outcome |
|---|---|---|---|---|
| 1 | **Fashion-tuned backbone** — swap general CLIP for Marqo-FashionSigLIP | The relevance signal is garment category and type. A model fine-tuned on fashion products should separate shirts, kurtas, sarees, bags and shoes better than a general image–text model. Same OpenCLIP API, so it is a drop-in change. | Larger model, slower CPU encoding; no retraining | **Implemented and kept** |
| 2 | **Flip test-time augmentation (TTA)** — average the normalised embeddings of the query and its horizontal mirror | Product photos are sometimes mirrored or near-symmetric, and small left–right asymmetries (prints, collars, logos) can move the nearest neighbours. Averaging two views is training-free and deterministic. | Doubles query encoding at query time; no extra storage | **Implemented and kept** (selected on dev: **on**) |
| 3 | **Colour-aware re-ranking** — blend a foreground CIELAB histogram into the top 50 | The catalogue labels include base colour, and two pieces that share a colour and a silhouette should be close neighbours. Re-ranking 50 candidates is cheap and leaves the index untouched. | Small retrieval overhead when enabled; histogram extraction at query time | **Implemented, tested, rejected for the default** (α = 0) |
| — | Approximate index (FAISS HNSW / IVF-PQ) | Would speed up retrieval at scale | At 1,000 vectors exact search is already sub-millisecond and loss-free | Not worth it at this scale; documented as a scale path |

The brief asks for at least two improvements, at least one implemented, with a
before/after comparison. Three candidate improvements were built; two made the final
system (after dev selection) and one was rejected on evidence. That rejection is
reported as part of the result rather than hidden.

## 3. How the choices were made

- **Relevance:** two catalogue items are relevant when they share the same `article_type`;
  the query item itself is always excluded. This is a proxy for “same kind of product”.
- **Dev split:** 301 queries (30%, stratified by `article_type`, seed 7). Only dev queries
  were used to choose flip TTA and the colour weight.
- **Grid:** 2 flip settings × 9 colour weights (0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
  0.40, 0.50) = 18 configurations of FashionSigLIP, all evaluated on dev.
- **Selection rule:** highest dev Precision@5, then mAP@5; exact ties go to the simpler
  configuration (no flip TTA, then smaller colour weight). No test query influenced the
  choice.
- **Test split:** 699 queries (70%), each configuration evaluated once. 95% confidence
  intervals come from a paired bootstrap over queries (2,000 resamples, seed 123).
- **Everything else held constant:** same catalogue, same image files, same exact-search
  ranking code (`tantu/evaluation.py`), same top-5 cut-off.

## 4. Dev sweep

Dev Precision@5 and mAP@5 for every grid point (301 queries):

| Flip TTA | Colour α | Dev Precision@5 | Dev mAP@5 | Δ Precision@5 vs α = 0 |
|---|---:|---:|---:|---:|
| Off | 0% | 78.5% | 74.8% | — |
| Off | 5% | 77.9% | 73.9% | −0.6 pts |
| Off | 10% | 76.4% | 72.0% | −2.1 pts |
| Off | 15% | 74.9% | 69.3% | −3.6 pts |
| Off | 20% | 72.6% | 67.0% | −5.9 pts |
| Off | 25% | 70.6% | 65.0% | −7.8 pts |
| Off | 30% | 68.9% | 63.2% | −9.6 pts |
| Off | 40% | 65.5% | 59.6% | −13.0 pts |
| Off | 50% | 62.8% | 56.2% | −15.7 pts |
| **On** | **0%** | **78.8%** | **75.4%** | — |
| On | 5% | 78.5% | 74.9% | −0.3 pts |
| On | 10% | 77.3% | 73.0% | −1.5 pts |
| On | 15% | 75.4% | 70.3% | −3.4 pts |
| On | 20% | 72.6% | 67.2% | −6.2 pts |
| On | 25% | 70.6% | 65.1% | −8.2 pts |
| On | 30% | 68.4% | 63.3% | −10.4 pts |
| On | 40% | 65.2% | 59.6% | −13.6 pts |
| On | 50% | 63.1% | 56.7% | −15.7 pts |

With flip TTA **off**, the best dev Precision@5 is 78.5% at colour weight 0%. With flip TTA **on**, the best dev Precision@5 is 78.8% at colour weight 0%. At α = 0, turning flip TTA on moves dev Precision@5 from 78.5% to 78.8% (+0.3 pts) and dev mAP@5 from 74.8% to 75.4% (+0.6 pts). At the selected flip setting, the best non-zero colour weight (5%) still trails α = 0 on dev Precision@5 (78.5% vs 78.8%) and mAP@5 (74.9% vs 75.4%). The selection rule therefore picks **flip TTA = on, colour weight = 0%**.

## 5. Held-out before/after

| Configuration | Backbone | Flip TTA | Colour weight | Precision@5 | mAP@5 | Recall@5 | Hit rate@5 | Query time |
|---|---|---|---:|---:|---:|---:|---:|---:|
| General CLIP, cosine top-5 — baseline | OpenCLIP ViT-B/32 (LAION-2B) | off | off | 79.3% | 75.4% | 11.2% | 95.9% | 235 ms |
| CLIP + flip — ablation | OpenCLIP ViT-B/32 (LAION-2B) | on | off | 79.8% | 75.8% | 11.3% | 95.7% | 498 ms |
| FashionSigLIP — ablation | Marqo-FashionSigLIP | off | off | 80.5% | 76.4% | 11.2% | 97.0% | 671 ms |
| FashionSigLIP + colour 15% — tested, not selected | Marqo-FashionSigLIP | on | 15% | 75.7% | 70.8% | 10.3% | 96.3% | 1,221 ms |
| **FashionSigLIP + flip TTA** — final system | Marqo-FashionSigLIP | on | off | **81.1%** | 77.2% | 11.3% | 97.1% | 1,221 ms |

- **Backbone effect** (single view, no colour): FashionSigLIP moves test Precision@5
  from 79.3% to 80.5%, a change of +1.2 points.
- **Flip TTA effect** on FashionSigLIP: Precision@5 80.5% → 81.1%
  (+0.5 points).
- **Colour re-ranking at 15%** on top of the selected flip setting: Precision@5
  75.7%, versus 81.1% for the final system (−5.3 points).

Flip TTA was kept because it improved dev Precision@5; on test it changed Precision@5 by +0.5 points over the same backbone without TTA.

**How to read the size of the lift.** The baseline already reaches 95.9% Hit rate@5,
so most queries find at least one same-type neighbour either way; the improvement is
about how many of the five slots are filled correctly. The gain is modest but positive on
this test split: the 95% bootstrap interval for the P@5 lift lies above zero
(+0.5 to +3.0 points). Recall@5 stays low for both systems (11.2% → 11.3%) because some
article types contain dozens or 150 products (a T-shirt query has 149 relevant items, so
the top 5 can recall at most 3.4% of them). Precision@5 and mAP@5 are the more readable
headline at this catalogue composition.

## 6. The rejected improvement: colour re-ranking

**Hypothesis.** Visual embeddings capture shape, category and some colour, but two
garments of the same type in different colours can sit close together. A lightweight
colour descriptor could sharpen the top of the ranking: extract a 216-d soft trilinear
histogram over a 6 × 6 × 6 CIELAB grid from foreground pixels, take the cosine similarity
between query and candidate histograms, and blend it with the visual cosine score for
the top 50 FAISS candidates:

```
final_score = (1 − α) × visual_cosine + α × colour_similarity        (clipped at 0 for display)
```

Foreground pixels are separated from the backdrop using the median border colour with a
soft distance weight; busy lifestyle images fall back to the full frame. The descriptor
is implemented in `tantu/color.py` and covered by `tests/test_search.py`.

**What happened.** On the dev split, every non-zero colour weight was worse than visual
only:

| Flip TTA | Metric | α = 0% | α = 5% | α = 10% | α = 15% | α = 20% | α = 30% | α = 50% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Off | Precision@5 | 78.5% | 77.9% | 76.4% | 74.9% | 72.6% | 68.9% | 62.8% |
| Off | mAP@5 | 74.8% | 73.9% | 72.0% | 69.3% | 67.0% | 63.2% | 56.2% |
| On | Precision@5 | 78.8% | 78.5% | 77.3% | 75.4% | 72.6% | 68.4% | 63.1% |
| On | mAP@5 | 75.4% | 74.9% | 73.0% | 70.3% | 67.2% | 63.3% | 56.7% |

On the test split, the pre-declared 15% colour row scored Precision@5
**75.7%** and mAP@5 **70.8%**, compared with
**81.1%** and **77.2%** for the final system.

**Why it happened.** With category-level relevance, colour is a weak and noisy signal
relative to garment shape. Two black dresses are usually both relevant, while a red
shirt and a red saree are not; blending 15% colour was enough to swap a correct
same-type neighbour for a differently-shaped item with a matching palette. The
histogram also uses only foreground statistics, which is noisy on small accessories and
on patterned garments where background colour dominates.

**Why it is still in the code.** A colour switch is useful for a human looking for “this
print in another colour”, and the UI exposes it as an optional re-rank weight (0–30%) so
the effect can be inspected. It is off by default (`DEFAULT_COLOR_ALPHA = 0.0` in
`tantu/config.py`) and the headline system never uses it. This is why the docs and UI
describe colour re-ranking as *tested and rejected*, not as part of the improvement.

## 7. Latency trade-off

| Path | Baseline (OpenCLIP ViT-B/32, single view) | Final (FashionSigLIP + flip TTA) |
|---|---:|---:|
| Query encoding | 235 ms | 1,221 ms |
| FAISS retrieval | 0.270 ms | 0.278 ms |
| **Total per query** | **235 ms** | **1,221 ms** |

On this CPU a query took 235 ms at baseline and 1,221 ms with the final system (5.2× slower); virtually all of it was image encoding (FAISS retrieval took under 0.3 ms). Flip TTA is the main extra cost because it encodes the query twice. The accuracy gain is not free on CPU: the domain-tuned backbone is
heavier than ViT-B/32 and flip TTA encodes two views per query. Retrieval itself is a
small fraction of query time. If latency became critical, the next steps would be GPU
inference, ONNX export or quantisation; switching off flip TTA or colour re-ranking in
the UI gives a cheaper query path.

## 8. Real examples from the test split

These test-split queries met a strict example filter: the final system gained at least two same-type hits and reached at least four out of five. They are illustrative, not a random sample.

| # | Query | Article type | Baseline hits | Final hits | Extra hits |
|---:|---|---|---:|---:|---:|
| 1 | United Colors of Benetton Women Yellow T-shirt (`19974`) | Tshirts | 1 / 5 | 5 / 5 | +4 |
| 2 | Mineral Cream Dress (`49631`) | Dresses | 1 / 5 | 5 / 5 | +4 |
| 3 | Flying Machine Men Pack of 2 Stripes Red Blue Tshirts (`14064`) | Tshirts | 2 / 5 | 5 / 5 | +3 |

The Benchmark view shows the actual result thumbnails side by side for the first two examples.

## 9. Per-category breakdown (test split)

Across 29 article types, Precision@5 improved in **15**, was unchanged in **5** and fell in **9**. Largest gains: Dresses (+19.2 pts, 24 queries), Sandals (+10.9 pts, 11 queries), Track Pants (+7.5 pts, 16 queries). Largest declines: Wallets (−17.1 pts, 7 queries), Shorts (−15.2 pts, 21 queries), Heels (−9.4 pts, 17 queries). Categories with only a handful of test queries are noisy; the paired overall result is the headline.

| Article type | Test queries | Baseline P@5 | Final P@5 | Δ P@5 | Baseline mAP@5 | Final mAP@5 |
|---|---:|---:|---:|---:|---:|---:|
| Tshirts | 105 | 80.8% | 82.1% | +1.3 pts | 75.8% | 78.2% |
| Shirts | 77 | 95.6% | 97.7% | +2.1 pts | 94.3% | 96.2% |
| Kurtas | 59 | 88.8% | 90.5% | +1.7 pts | 85.0% | 87.1% |
| Tops | 53 | 57.0% | 62.6% | +5.7 pts | 46.5% | 52.1% |
| Casual Shoes | 35 | 68.0% | 73.1% | +5.1 pts | 64.1% | 68.7% |
| Sports Shoes | 31 | 82.6% | 83.9% | +1.3 pts | 78.9% | 77.9% |
| Handbags | 28 | 94.3% | 93.6% | −0.7 pts | 94.3% | 92.1% |
| Jeans | 28 | 94.3% | 98.6% | +4.3 pts | 93.4% | 98.4% |
| Trousers | 28 | 84.3% | 87.1% | +2.9 pts | 82.4% | 84.3% |
| Watches | 28 | 100.0% | 100.0% | 0.0 pts | 100.0% | 100.0% |
| Dresses | 24 | 51.7% | 70.8% | +19.2 pts | 43.5% | 67.9% |
| Shorts | 21 | 80.0% | 64.8% | −15.2 pts | 76.2% | 59.3% |
| Heels | 17 | 84.7% | 75.3% | −9.4 pts | 79.7% | 68.6% |
| Sunglasses | 17 | 100.0% | 100.0% | 0.0 pts | 100.0% | 100.0% |
| Sweatshirts | 17 | 61.2% | 60.0% | −1.2 pts | 53.8% | 50.8% |
| Track Pants | 16 | 72.5% | 80.0% | +7.5 pts | 67.3% | 78.1% |
| Sarees | 15 | 100.0% | 100.0% | 0.0 pts | 100.0% | 100.0% |
| Backpacks | 11 | 87.3% | 85.5% | −1.8 pts | 84.3% | 82.8% |
| Formal Shoes | 11 | 87.3% | 92.7% | +5.5 pts | 81.3% | 89.7% |
| Sandals | 11 | 58.2% | 69.1% | +10.9 pts | 52.9% | 63.1% |
| Jackets | 9 | 40.0% | 37.8% | −2.2 pts | 33.1% | 26.4% |
| Kurtis | 9 | 11.1% | 17.8% | +6.7 pts | 5.6% | 10.0% |
| Sweaters | 8 | 65.0% | 67.5% | +2.5 pts | 62.0% | 61.0% |
| Belts | 7 | 97.1% | 97.1% | 0.0 pts | 96.6% | 96.6% |
| Caps | 7 | 82.9% | 74.3% | −8.6 pts | 82.1% | 72.0% |
| Flats | 7 | 28.6% | 28.6% | 0.0 pts | 22.4% | 18.3% |
| Leggings | 7 | 74.3% | 77.1% | +2.9 pts | 66.8% | 74.5% |
| Wallets | 7 | 77.1% | 60.0% | −17.1 pts | 75.3% | 59.3% |
| Skirts | 6 | 26.7% | 20.0% | −6.7 pts | 23.7% | 16.2% |

## 10. What was not done, and what comes next

- **No model fine-tuning.** Both encoders are used as pre-trained models. With only
  1,000 images and category labels, fine-tuning risks overfitting and would make the
  comparison against a pre-trained baseline less clean.
- **No human style labels.** Adding a few hundred triplets (“which of these two looks
  more like the query?”) would let us evaluate style similarity directly and would be
  the right setting to re-test colour re-ranking under.
- **Next accuracy steps:** a small cross-encoder or vision-language re-ranker on the
  top 20–50, multi-crop queries for flat-lays, and optional text refinement in the shared
  SigLIP space.
- **Next scale steps:** FAISS HNSW or IVF-PQ beyond ~100k vectors, metadata filters, and
  Qdrant or pgvector once updates and multi-user access matter. See
  [`TECHNOLOGY.md`](TECHNOLOGY.md).
- **Next engineering steps:** batch/multi-image queries, query result caching, ONNX or
  GPU inference, and a CI job that runs `pytest` on every change.

## 11. Reproducing this note

```bash
python scripts/prepare_dataset.py    # only if data/images or data/catalog.csv are missing
python scripts/build_index.py        # only if data/index is missing
python scripts/benchmark.py          # rewrites reports/benchmark.json + dev_sweep.json
python -m pytest -q                  # verifies metrics, index alignment, search and API
```

The benchmark script is deterministic given the stored images, catalogue and model
weights; bootstrap resampling uses a fixed seed (123). Latency numbers will vary by
machine.
