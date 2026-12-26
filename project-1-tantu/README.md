# Tantu — Textile Image Similarity Search

**LabhTex AI/ML Engineer assignment · Project 1**

Tantu lets you search a catalogue of **1,000 fashion and textile product images** by
showing it a photo. Upload a garment picture or start from a catalogue piece, and it
returns the **top 5 visually nearest products with match scores**. The final retriever is
**Marqo-FashionSigLIP (768-d)** with query-side flip test-time augmentation (selected on
the dev split), stored in an exact **FAISS `IndexFlatIP`** index. It is benchmarked
against a general **OpenCLIP ViT-B/32** baseline on the same held-out queries.

| | |
|---|---|
| **Live demo** | `uvicorn app:app --host 127.0.0.1 --port 8000` → <http://127.0.0.1:8000> (prebuilt index included) |
| **Model** | Marqo-FashionSigLIP (`hf-hub:Marqo/marqo-fashionSigLIP`, 768-d) |
| **Baseline** | OpenCLIP ViT-B/32 LAION-2B (`hf-hub:laion/CLIP-ViT-B-32-laion2b-s34b-b79k`, 512-d) |
| **Vector store** | FAISS `IndexFlatIP` over L2-normalised vectors → exact cosine similarity |
| **Dataset** | 1,000 products · 29 article types · Lamoda high-resolution subset of Fashion Product Images (MIT) |
| **Benchmark split** | 301 dev queries for tuning · 699 test queries reported once |
| **Supporting notes** | [Technology selection](docs/TECHNOLOGY.md) · [Improvement note](docs/IMPROVEMENT.md) · [Raw benchmark JSON](reports/benchmark.json) |

---

## Results at a glance

Held-out test split, **699 queries**, relevance = same `article_type` (the
query product itself excluded), top-5 results, exact cosine search for both systems.

| Metric | Baseline: general CLIP | Improved: FashionSigLIP + flip TTA | Change |
|---|---:|---:|---:|
| **Precision@5** | 79.3% | **81.1%** | **+1.7 pts (+2.2%)** |
| **mAP@5** | 75.4% | **77.2%** | +1.7 pts (+2.3%) |
| **Recall@5** | 11.2% | 11.3% | +0.1 pts (+0.8%) |
| **Hit rate@5** | 95.9% | 97.1% | +1.3 pts |
| **Query latency (CPU, median)** | 235 ms | 1,221 ms | 5.2× slower |

Paired bootstrap 95% confidence intervals (2,000 resamples over queries):
**Precision@5 lift +0.5 to +3.0 points**, **mAP@5 lift +0.3 to +3.2 points**.

In plain terms: at baseline, about 4.0 of the five returned pieces shared the
query's article type; the final system returns about 4.1 of five, and puts the
matches higher in the list. Recall@5 looks low (11.2% → 11.3%) because the
relevance set is large for big categories (a T-shirt query has 149 same-type products, so
the top five can recall at most 3.4% of them); Precision@5 and mAP@5 are the clearer
headline for a top-5 interface.

The dev sweep selected **flip TTA = on** and **colour weight = 0%**. Flip TTA alone changed test Precision@5 by +0.5 points on the same backbone. Colour re-ranking was tested at 15% and at every other non-zero weight but lowered dev Precision@5 at all of them, so it is left out of the final system and remains an optional switch in the UI.

### Ablation — every change tested on the same 699 test queries

| Configuration | Backbone | Flip TTA | Colour weight | Precision@5 | mAP@5 | Recall@5 | Hit rate@5 | Query time |
|---|---|---|---:|---:|---:|---:|---:|---:|
| General CLIP, cosine top-5 — baseline | OpenCLIP ViT-B/32 (LAION-2B) | off | off | 79.3% | 75.4% | 11.2% | 95.9% | 235 ms |
| CLIP + flip — ablation | OpenCLIP ViT-B/32 (LAION-2B) | on | off | 79.8% | 75.8% | 11.3% | 95.7% | 498 ms |
| FashionSigLIP — ablation | Marqo-FashionSigLIP | off | off | 80.5% | 76.4% | 11.2% | 97.0% | 671 ms |
| FashionSigLIP + colour 15% — tested, not selected | Marqo-FashionSigLIP | on | 15% | 75.7% | 70.8% | 10.3% | 96.3% | 1,221 ms |
| **FashionSigLIP + flip TTA** — final system | Marqo-FashionSigLIP | on | off | **81.1%** | 77.2% | 11.3% | 97.1% | 1,221 ms |

Read the explored colour re-ranking row as a **negative result**: it was implemented,
tested and left out of the default configuration. Details and the dev sweep are in
[docs/IMPROVEMENT.md](docs/IMPROVEMENT.md).

---

## Screenshots

| Search — empty state | Search — apparel result |
|---|---|
| ![Tantu home with six sample queries](docs/screenshots/01-search-empty.png) | ![Tantu results for a powder-blue saree](docs/screenshots/02-search-apparel.png) |

| Search — accessory result with retrieval settings | Benchmark — before & after |
|---|---|
| ![Tantu results for an indigo handbag with settings open](docs/screenshots/03-search-accessory-settings.png) | ![Tantu benchmark KPIs and ablation](docs/screenshots/07-benchmark-top.png) |

The full-page benchmark capture is
[`docs/screenshots/06-benchmark-full.png`](docs/screenshots/06-benchmark-full.png), the
method page is
[`docs/screenshots/08-method-full.png`](docs/screenshots/08-method-full.png), a search
from an uploaded image (a mirrored, cropped re-photograph of a catalogue dress) is
[`docs/screenshots/04-search-upload.png`](docs/screenshots/04-search-upload.png), the
optional colour switch in action is
[`docs/screenshots/05-search-upload-colour-option.png`](docs/screenshots/05-search-upload-colour-option.png),
and a 390 px mobile view is
[`docs/screenshots/09-mobile-search.png`](docs/screenshots/09-mobile-search.png).
All screenshots were captured from the running app with
[`scripts/capture_screenshots.py`](scripts/capture_screenshots.py).

---

## What is included

- **Working web demo** — a single-page app served by FastAPI:
  - upload by browsing or drag-and-drop (JPG, PNG, WebP, ≤ 12 MB, ≤ 40 MP);
  - six curated sample queries spanning apparel, accessories and footwear;
  - top-5 results with a **match score** (positive cosine similarity × 100), rank, article
    type, base colour and a similarity meter;
  - retrieval settings: flip TTA on/off, optional colour re-rank weight 0–30%, and
    “back to samples”; the query piece itself is always excluded from its own results;
  - a **Benchmark** view rendered from `reports/benchmark.json` (KPIs with confidence
    intervals, baseline-vs-improved summary, ablation table, side-by-side example
    queries, per-category breakdown, protocol notes);
  - a **Method** view with the pipeline, technology choices and limitations.
- **Command-line search** — `scripts/query.py` for single-image or sample queries.
- **Reproducible data and index pipeline** — `scripts/prepare_dataset.py`,
  `scripts/build_index.py`.
- **Benchmark script** — `scripts/benchmark.py` (dev sweep, ablations, bootstrap,
  latency, examples, per-category breakdown → `reports/benchmark.json`).
- **Tests** — metric maths, artefact integrity, colour descriptor, search engine and API
  contract (`pytest`).
- **Documentation** — this README, [technology selection note](docs/TECHNOLOGY.md),
  [improvement note](docs/IMPROVEMENT.md), screenshots.

---

## Quick start

**Requirements:** Python 3.11+ (developed and tested on Python 3.13), about 2–3 GB of
free disk space, and internet access on the first run so `open_clip` can cache model
weights from Hugging Face. No GPU, API key, database server or Node toolchain is needed.

Prebuilt artefacts are included: `data/images/` (1,000 JPEGs), `data/catalog.csv`,
`data/index/` (FAISS indexes and embedding matrices) and `reports/benchmark.json`.

```bash
# 1. Install dependencies (inside a virtual environment if you prefer)
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Start the web app (first start downloads and loads FashionSigLIP, ~20–40 s on CPU)
uvicorn app:app --host 127.0.0.1 --port 8000
#    → open http://127.0.0.1:8000
#    → interactive API docs at http://127.0.0.1:8000/docs
```

> On Windows I used the `py` launcher (`py -m uvicorn app:app ...`); `python` works the
> same way once the environment is active.

### Command line

```bash
# Search with a catalogue sample (prints top 5, scores and timings)
python scripts/query.py --sample-id 52883

# Search with your own image, optionally with the optional colour re-ranker (15%)
python scripts/query.py --image path/to/photo.jpg --color-alpha 0.15

# Machine-readable output, or disable flip TTA
python scripts/query.py --sample-id 52883 --json
python scripts/query.py --sample-id 52883 --no-flip
```

### Tests

```bash
python -m pytest -q
```

The API tests load the FashionSigLIP model once, so the full suite takes about half a
minute on CPU. `tests/test_metrics.py` runs in milliseconds.

---

## Rebuilding everything from scratch

The prebuilt files are enough to run the app. To regenerate them:

```bash
# 1. Download three ~290 MB parquet shards, curate 1,000 products, resize to 720 px JPEGs
python scripts/prepare_dataset.py

# 2. Embed with both models, build FAISS indexes and the optional colour features
python scripts/build_index.py          # ~11 min on the 4-core CPU used here

# 3. Run the dev sweep + test benchmark and write reports/benchmark.json
python scripts/benchmark.py            # ~14.4 min, including flip-view encoding

# 4. (Optional) Re-capture the documentation screenshots with the app running
python scripts/capture_screenshots.py  # needs `pip install playwright` + local Chrome
```

See [Reproducibility](#reproducibility--environment) for measured stage times.

---

## Dataset

- **Source:** [PestoRosso/lamoda-fashion-product-images](https://huggingface.co/datasets/PestoRosso/lamoda-fashion-product-images)
  on Hugging Face (MIT licence), a high-resolution subset of the Fashion Product Images
  dataset. Three `train_part_*.parquet` shards are fetched by the prepare script.
- **Curated sample:** 1,000 products chosen with a fixed seed (`42`) under per-category
  quotas: **690 apparel** (T-shirts 150, Shirts 110, Kurtas 85, Tops 75, Jeans 40,
  Trousers 40, Dresses 34, Shorts 30, Sweatshirts 25, Track Pants 23, Sarees 22, Kurtis 13,
  Jackets 13, Sweaters 11, Leggings 10, Skirts 9), **150 accessories** (Handbags 40,
  Watches 40, Sunglasses 25, Backpacks 15, Wallets 10, Belts 10, Caps 10) and **160
  footwear** (Casual Shoes 50, Sports Shoes 45, Heels 25, Sandals 15, Formal Shoes 15,
  Flats 10). That gives **29 `article_type` labels**, chosen to fit the 500–1,000 image
  requirement while keeping enough items per type to measure category-level retrieval.
- **Storage format:** longest edge resized to 720 px, JPEG quality 86, progressive and
  optimised → **35.3 MB** for 1,000 images in `data/images/<id>.jpg`.
- **Catalogue:** `data/catalog.csv` holds `id`, `filename`, `title`, `gender`,
  `master_category`, `sub_category`, `article_type`, `base_color`, `season`, `usage`,
  stored/original dimensions, and the benchmark split. Rows are sorted by `id`; index
  row *i* corresponds to catalogue row *i*.
- **Benchmark split:** a stratified 30/70 split by `article_type` (seed `7`), with at
  least two dev items per type → **301 dev** and **699 test** queries. The split column
  lives in the catalogue; no test query is used to choose settings.
- **Curated demo samples** (`data/samples.json`): powder-blue saree (52883), crimson
  check shirt (6012), print-block kurti (56812), indigo handbag (21544), blush runner
  (4149), crimson-dial watch (8144).

Full counts are recorded in `data/manifest.json`. The raw parquet shards (~870 MB) are
not part of the submission; `scripts/prepare_dataset.py` re-downloads them.

---

## How it works

```mermaid
flowchart LR
  subgraph Offline["Offline · scripts/build_index.py"]
    A[Lamoda parquet shards] --> B[prepare_dataset.py<br/>1,000 products · 720 px JPEG]
    B --> C[Marqo-FashionSigLIP<br/>768-d · L2-normalised]
    C --> D[(FAISS IndexFlatIP<br/>fashion_siglip.faiss + .npy)]
    B --> E[OpenCLIP ViT-B/32<br/>512-d · baseline index]
    B --> F[Foreground CIELAB histogram<br/>216-d · optional]
  end

  subgraph Online["Online · app.py"]
    U[Upload or sample id] --> V[Validate · EXIF rotate · RGB]
    V --> W[FashionSigLIP encode<br/>flip TTA: original + mirror]
    W --> X[FAISS exact cosine top-5]
    X --> Y[Top 5 + match scores]
    Y --> Z[Web UI / CLI]
  end

  D --> X
  C -. benchmark .-> Q[scripts/benchmark.py<br/>301 dev · 699 test]
  E -. benchmark .-> Q
  F -. optional re-rank .-> Q
```

1. **Prepare** — images are decoded, resized to a 720 px longest edge, re-encoded as JPEG
   and given deterministic dev/test split labels.
2. **Embed** — each catalogue image is passed through Marqo-FashionSigLIP (via
   `open_clip`) and L2-normalised to a 768-d unit vector. The baseline model produces
   512-d vectors for the same catalogue. A 216-d foreground CIELAB histogram is also
   computed for every image; it is only used when colour re-ranking is switched on.
3. **Index** — vectors are written to FAISS `IndexFlatIP`; because both vectors are unit
   length, the inner product is the cosine similarity and the search is exact.
4. **Query** — an uploaded image or sample is validated (JPG/PNG/WebP, ≤ 12 MB, ≤ 40 MP),
   EXIF-rotated, composited onto white if transparent, and encoded. With flip TTA the
   encoder averages the L2-normalised embeddings of the image and its horizontal mirror,
   then re-normalises. FAISS returns the top 5 (with the sample id excluded when the
   query comes from the catalogue).
5. **Score** — the match percentage shown is `max(0, cosine similarity) × 100` for the
   default visual path. When colour re-ranking is enabled, the top 50 visual candidates
   are re-scored as `(1 − α) × visual + α × colour` and re-sorted; the colour component
   is shown separately. **The default is α = 0 (visual only).**
6. **Serve** — FastAPI loads the model once at start-up and keeps the index in memory;
   uploads are processed in memory and never stored or added to the catalogue.

Default retrieval settings come from `tantu/config.py` and are exposed by `/api/health`:
flip TTA **on**, colour weight **0%**, `top_k = 5`.
They match the configuration selected on the dev split (flip TTA = on, colour weight = 0%).

---

## Benchmark protocol

- **Relevance proxy:** two products are relevant when they share the same `article_type`.
  The query product itself is always excluded. This is objective and reproducible, but it
  is a label proxy, not a human judgement of style similarity.
- **Why a proxy:** the dataset has no human “similar style” annotations. `article_type`
  is the finest-grained, well-populated label available for every item, and it directly
  tests whether a retriever finds the same kind of garment or accessory.
- **Tuning:** only the 301 **dev** queries are used to choose query-side settings (flip
  TTA on/off × colour weight α ∈ {0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50};
  18 grid points). Ranking rule: highest Precision@5, then mAP@5; exact ties go to the
  simpler option (no flip TTA, then smaller α).
- **Reporting:** every configuration is evaluated on the 699 **test** queries once, using
  the same catalogue, relevance sets and exact-search ranking code. Test queries are
  never used to select settings.
- **Uncertainty:** a paired bootstrap over test queries (2,000 resamples, seed
  123) gives 95% confidence intervals for the Precision@5 and mAP@5 lifts. Because the
  same queries are used for both systems, the interval is on the per-query difference.
- **Metrics:** Precision@5 (share of five results with the same type), Recall@5 (share of
  all same-type items in the catalogue that appear in the top five), mAP@5 (average
  precision with rank-aware credit) and Hit rate@5 (share of queries with at least one
  same-type result).
- **Latency:** single-query CPU median over 6 warm query encodings
  and 200 retrieval repeats, measured on the machine that produced
  the report. It is a relative comparison, not a hardware benchmark.

| Flip TTA | α = 0% | α = 5% | α = 10% | α = 15% | α = 20% | α = 25% | α = 30% | α = 40% | α = 50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Off | 78.5% / 74.8% | 77.9% / 73.9% | 76.4% / 72.0% | 74.9% / 69.3% | 72.6% / 67.0% | 70.6% / 65.0% | 68.9% / 63.2% | 65.5% / 59.6% | 62.8% / 56.2% |
| On | **78.8% / 75.4%** | 78.5% / 74.9% | 77.3% / 73.0% | 75.4% / 70.3% | 72.6% / 67.2% | 70.6% / 65.1% | 68.4% / 63.3% | 65.2% / 59.6% | 63.1% / 56.7% |

Each cell is **dev Precision@5 / dev mAP@5**; the bold cell is the configuration selected on dev.

---

## Assumptions and limitations

- **Style similarity is approximated by category labels.** “Same article type” cannot
  tell a plain shirt from a printed one, and it can rank a visually similar top and
  T-shirt pair as a miss. A human-labelled style triplet set would measure the product
  goal more directly.
- **The benchmark queries are catalogue images.** The 699 test queries are products from
  the same catalogue, not user photos. Upload behaviour (different lighting, backgrounds,
  crops) is exercised in the UI and tests but is not quantified by the reported metrics.
- **The catalogue is small and curated.** 1,000 studio/lifestyle product images across
  29 types; some types have only 9–13 items, so per-category numbers are noisy and shown
  as directional. Results may not transfer to field photos, fabric close-ups or much
  larger catalogues without re-evaluation.
- **Match % is relative similarity, not a calibrated probability.** It is the positive
  part of a cosine similarity × 100. Scores are only comparable within the same model
  and settings.
- **The optional colour re-ranker assumes a clean backdrop.** Its descriptor estimates
  the background from image borders, and busy lifestyle photos fall back to the whole
  frame. On this benchmark it also reduced category precision at every non-zero weight,
  which is why it is off by default.
- **Accuracy costs CPU time.** On this CPU a query took 235 ms at baseline and 1,221 ms
  with the final system (5.2× slower); virtually all of it was image encoding (FAISS
  retrieval took under 0.3 ms). Flip TTA is the main extra cost because it encodes the
  query twice. Retrieval stays sub-millisecond at 1,000 vectors; image encoding dominates.
  GPU or ONNX export would be the next latency step, and approximate indexes only become
  worthwhile at much larger catalogue sizes.
- **Single-label metadata.** Each product has one `article_type` and one `base_color`
  from the source dataset; fine-grained attributes such as fabric, weave or occasion are
  not labelled and are not searched.
- **Scope of the interface.** Image-only single-query search; no text search, filters,
  pagination beyond `top_k`, personalisation, authentication or persistence of uploads.
  It is a single-user demo, not a production service.
- **First-run network dependency.** Model weights are downloaded from Hugging Face and
  cached locally on first use. Upload size and pixel limits (12 MB, 40 MP) are enforced
  in the API and the browser client.

---

## API reference (short)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Single-page app (Search, Benchmark, Method) |
| `GET` | `/api/health` | Model name, indexed count, category count, default settings |
| `GET` | `/api/samples` | Six curated sample queries with metadata |
| `GET` | `/api/benchmark` | Contents of `reports/benchmark.json` |
| `GET` | `/images/{filename}` | Catalogue images used by the UI |
| `POST` | `/api/search` | Multipart search: `file` **or** `sample_id`, plus optional `top_k` (1–10), `flip_tta`, `color_alpha` (0–0.5) |

```bash
curl -X POST http://127.0.0.1:8000/api/search -F "sample_id=52883" -F "top_k=5"
curl -X POST http://127.0.0.1:8000/api/search -F "file=@photo.jpg" -F "flip_tta=true" -F "color_alpha=0"
```

The JSON response contains `query`, `results` (rank, id, title, article type, base
colour, gender, image URL, `score_pct`, `visual_pct`, `color_pct`) and `meta` (model,
catalogue size, candidates, settings, encode/search/API timings, score definition).
Interactive OpenAPI documentation is served at `/docs`.

---

## Repository layout

```text
LabhTex/
├── app.py                       FastAPI app and JSON API
├── tantu/                       Core library
│   ├── config.py                Paths, model specs, selected defaults
│   ├── embeddings.py            open_clip wrapper, flip TTA, image loading
│   ├── color.py                 Foreground CIELAB histogram descriptor (optional)
│   ├── search.py                FAISS search engine + optional colour re-rank
│   └── evaluation.py            Metrics, ranking, paired bootstrap
├── scripts/
│   ├── prepare_dataset.py       Download + curate 1,000 images + catalogue
│   ├── build_index.py           Embed catalogue with both models + FAISS indexes
│   ├── benchmark.py             Dev sweep, test ablations, latency, examples
│   ├── query.py                 Command-line search
│   └── capture_screenshots.py   Playwright capture of docs/screenshots
├── web/                         index.html, styles.css, app.js, local fonts
├── tests/                       pytest suite (metrics, search, API)
├── data/
│   ├── images/                  1,000 JPEGs (720 px, 35.3 MB)
│   ├── index/                   fashion_siglip + clip_vit_b32 FAISS/.npy/.json, color_features.npy
│   ├── catalog.csv              Metadata, sorted by id
│   ├── manifest.json            Dataset counts and provenance
│   └── samples.json             Six curated demo queries
├── reports/
│   ├── benchmark.json           Full machine-readable results (source for the UI)
│   ├── dev_sweep.json           Dev grid used for selection
│   └── benchmark.log            Cleaned stdout/stderr log of the submitted benchmark run
├── docs/
│   ├── TECHNOLOGY.md            Model and vector-store selection note
│   ├── IMPROVEMENT.md           Improvement note (implemented + rejected ideas)
│   └── screenshots/             PNG screenshots captured from the running app
├── requirements.txt
└── README.md
```

Not included in the submission archive: `data/raw/` (the ~870 MB source parquet shards),
build/debug sheets and caches. They are regenerated or ignored as described in
`.gitignore`.

---

## Reproducibility & environment

| Component | Version / value |
|---|---|
| OS / CPU | Windows 11, 4 physical cores / 8 logical threads, CPU only (no CUDA) |
| Python | 3.13.2 |
| torch / torchvision | 2.14.0+cpu / 0.29.2 |
| open_clip_torch | 4.3.0 |
| transformers / huggingface_hub | 5.27.1 / 2.8.0 |
| faiss-cpu | 1.16.1 |
| numpy / pandas / Pillow | 2.2.2 / 2.2.3 / 12.2.0 |
| FastAPI / Uvicorn | 0.136.0 / 0.44.0 |
| Benchmark report generated | 25 Dec 2026, 16:13 UTC |
| Benchmark runtime | 14.4 min |

Measured stage times on this machine: dataset preparation (download + resize 1,000
images) ≈ 4 min with shards cached; index build ≈ 11.2 min (FashionSigLIP 494 s,
colour features 46 s, OpenCLIP ViT-B/32 167 s); benchmark ≈ 14.4 min
(including flipped-view encoding for both models). Seeds are fixed: curation `42`,
split `7`, bootstrap `123`.

Model weights are cached by Hugging Face under `~/.cache/huggingface`; they are not
redistributed in this repository.

---

## Assignment checklist

| Requirement | Where |
|---|---|
| 500–1,000 fashion/textile images | 1,000 curated products across 29 types → [Dataset](#dataset) |
| CLIP / OpenCLIP / SigLIP embeddings | Marqo-FashionSigLIP + OpenCLIP ViT-B/32 via `open_clip` |
| Vector store (FAISS / Chroma / Qdrant / pgvector) | FAISS `IndexFlatIP` → `data/index/` |
| Top 5 results with similarity scores | Search view, `POST /api/search`, `scripts/query.py` |
| Upload UI or CLI | Both: drag-and-drop / browse upload in the web app, plus `scripts/query.py` |
| Explain model & vector DB choice vs. alternatives | [docs/TECHNOLOGY.md](docs/TECHNOLOGY.md) and Method view |
| At least 2 improvements, implement ≥ 1, show before/after | Domain-tuned backbone + flip TTA (selected on dev); colour re-rank tested and rejected → [docs/IMPROVEMENT.md](docs/IMPROVEMENT.md), Benchmark view |
| Source code, README, setup | This repository and README |
| Technology selection note | [docs/TECHNOLOGY.md](docs/TECHNOLOGY.md) |
| At least 3 screenshots | 9 PNGs in [docs/screenshots](docs/screenshots) and [Screenshots](#screenshots) |
| Improvement note | [docs/IMPROVEMENT.md](docs/IMPROVEMENT.md) |
| Assumptions and limitations | [above](#assumptions-and-limitations), and Method view |

---

## Credits and licences

- **Dataset:** [PestoRosso/lamoda-fashion-product-images](https://huggingface.co/datasets/PestoRosso/lamoda-fashion-product-images)
  (MIT), derived from the Fashion Product Images dataset by Param Aggarwal.
- **Models:** [Marqo-FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP)
  (Apache-2.0) and [OpenCLIP](https://github.com/mlfoundations/open_clip) LAION-2B
  ViT-B/32. Models are downloaded at runtime and remain under their own licences.
- **Libraries:** FAISS (MIT), PyTorch (BSD-3), FastAPI (MIT), Pillow (HPND), NumPy,
  pandas. Local UI fonts: Fraunces and Manrope (SIL Open Font License).
- Product images and metadata belong to their original source; they are included only
  as a small research/demo catalogue for this assignment.
