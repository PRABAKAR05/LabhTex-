# Technology selection note

This note explains the embedding model and vector store chosen for Tantu and compares
them with the realistic alternatives. The target workload is small and local: **1,000
fashion/textile product images, top-5 image-to-image retrieval, CPU only, no external
API keys, reproducible on a reviewer's laptop.**

## 1. Embedding model

### What the task needs

A query is an image, not text. The encoder therefore has to place visually similar
garments and accessories close together in one vector space, with no fine-tuning on our
side:

- recognise garment **category and silhouette** (shirt vs. kurti vs. dress, handbag vs.
  backpack, runner vs. heel);
- keep **print, pattern and colour** cues that separate two items of the same type;
- stay robust to background, crop and mirroring differences across product photos;
- run in a second or two per query on CPU and be usable through a plain Python API.

Because relevance in the benchmark is "same `article_type`", category-level semantics are
important. A model that only captures low-level texture would retrieve look-alike images
of the wrong product type.

### Options considered

| Option | Type / size | Strengths | Trade-offs | Verdict |
|---|---|---|---|---|
| **Marqo-FashionSigLIP** (`hf-hub:Marqo/marqo-fashionSigLIP`) | SigLIP ViT-B/16, 768-d, ~203 M params, Apache-2.0 | Fine-tuned on fashion product data; strong category, silhouette and detail matching; drop-in OpenCLIP model; CPU-friendly batching | Heavier than ViT-B/32 (~2× query encoding on CPU); 16-patch input costs more than B/32 | **Chosen for the improved system** |
| **OpenCLIP ViT-B/32 (LAION-2B)** (`hf-hub:laion/CLIP-ViT-B-32-laion2b-s34b-b79k`) | CLIP ViT-B/32, 512-d, ~151 M params | Fast on CPU, small, open, well-known; strong general baseline | General-domain training; weaker on fine-grained garment categories and prints | **Chosen as baseline** and ablation starting point |
| OpenAI CLIP ViT-B/32 | CLIP ViT-B/32, 512-d | Reference implementation; wide ecosystem | Same general-domain limits; weights require OpenAI/OpenCLIP mirrors rather than the Hugging Face hub flow used here | Rejected |
| SigLIP ViT-B/16 (general, e.g. WebLI) | SigLIP B/16, 768-d | Strong general image-text alignment | Not fashion-tuned; no reason to expect category precision over FashionSigLIP | Rejected |
| FashionCLIP / FashionCLIP 2.0 | CLIP fine-tuned on fashion | Fashion-specific, multimodal | Heavier or less standard packaging; Marqo-FashionSigLIP has stronger reported fashion retrieval and is a single OpenCLIP config | Rejected |
| DINOv2 ViT-B/14 | Self-supervised vision backbone | Excellent visual similarity and dense features | No image-text training, so no direct product-category signal; needs a classifier or fine-tune to reach label-level relevance | Rejected |
| Classical descriptors (colour histograms, HOG, pHash) | Tiny, interpretable | Very fast; good for near-duplicate lookups | Ignore category and shape; fail when the same garment is photographed differently | Used only as an **optional colour signal**, not the backbone |
| Hosted embeddings (e.g. Google Vision, AWS Rekognition, CLIP APIs) | API | No local model management | Network dependency, per-call cost, privacy and reproducibility concerns; unsuitable for offline review | Rejected |

### Why FashionSigLIP, and what the evidence says

The benchmark compares the general OpenCLIP baseline with Marqo-FashionSigLIP on the same
catalogue, queries, relevance definition and top-k, and reports the difference with a
paired bootstrap confidence interval. The dev split (30% of the catalogue, stratified by
article type) is used to choose query-side options; the test split (70%) is reported once.
Exact numbers are in [`README.md`](../README.md#results) and
[`reports/benchmark.json`](../reports/benchmark.json).

The headline improvement is the **domain-tuned backbone**. Query-side horizontal-flip
test-time augmentation (flip TTA, averaging the embedding of the query and its mirror)
was also tested, because product photos are sometimes mirrored or taken at an angle. The
dev split selected it (dev Precision@5 78.80% with flip TTA vs 78.47% without), so it is
enabled by default; it can be switched off in the UI or with `--no-flip` in the CLI.

**Colour re-ranking was tested and rejected.** The original hypothesis was that a
foreground CIELAB histogram (216-d, 6 × 6 × 6 bins) blended into the top-50 visual
candidates would reward two garments with the same base colour. On the dev split, every
non-zero colour weight lowered Precision@5 and mAP@5: colour similarity pulled visually
correct same-type neighbours down in favour of differently-shaped items that happened to
share a palette. The final system therefore leaves colour re-ranking **off by default**
(`color_alpha = 0`). The descriptor remains implemented, unit-tested and exposed as an
optional switch in the UI and API, so the idea can be inspected rather than hidden.

### Query-side options evaluated

| Option | What it does | Outcome |
|---|---|---|
| Flip TTA | Normalise the mean of the image embedding and the embedding of its horizontal mirror | Selected by the dev sweep only if it raised Precision@5 (see README) |
| Colour re-rank α ∈ {0, 0.05, …, 0.5} | Blend the top-50 visual cosine scores with foreground CIELAB histogram cosine similarity | **Rejected**: every α > 0 lowered dev Precision@5 and mAP@5; default α = 0 |
| Top-50 candidate list | Needed only when colour re-ranking is on | Bypassed in the default path, which uses exact top-5 |

## 2. Vector store

### What the task needs

- exact or near-exact top-k cosine search over **1,000 vectors** of 768 dimensions;
- a handful of queries per minute, single user, offline;
- straightforward persistence, backup and reproducibility;
- metadata lookup from a catalogue table (titles, article type, colour, gender).

At this size, an exhaustive inner-product scan over a 768 × 1,000 float32 matrix is a
single matrix–vector product (about 0.77 M multiply-adds) and finishes in well under a
millisecond on CPU.

### Options considered

| Option | Strengths | Trade-offs | Verdict |
|---|---|---|---|
| **FAISS `IndexFlatIP`** | Exact cosine/inner product; one index file; no server or extra service; trivial API; sub-millisecond at 1k–100k vectors | No built-in metadata filtering, persistence layer, authentication or concurrent-write story; application must supply those | **Chosen** |
| FAISS `IndexHNSWFlat` / `IVF-PQ` / `IVFFlat` | Sub-linear search at 10⁵–10⁹ vectors; memory savings with PQ | Approximate recall, training parameters, tuning and rebuilds that are unnecessary at 1,000 vectors | Deferred; documented scale path |
| Chroma | Embedded database with documents, metadata filters and persistence; good for RAG prototypes | Extra dependency and storage layer where a single NumPy/FAISS artefact already suffices; less natural fit for pure image vectors stored in-process | Rejected at this scale |
| Qdrant | Purpose-built vector service; payload filters, snapshots, filtering, hybrid search, scaling | Requires running and operating a service; overkill for a single-user 1,000-item demo | Rejected for now; good fit at multi-user scale |
| pgvector (PostgreSQL) | Vectors next to relational catalogue data; SQL joins and filtering; ACID updates | Requires a Postgres instance and extension; adds operational surface for a local demo | Rejected for now; good fit at multi-user scale |
| Milvus / Weaviate | Distributed or feature-rich vector platforms | Heavy operational footprint | Rejected |

### Why exact search is the right trade-off here

Approximation only starts to pay when the catalogue no longer fits comfortably in cache
or when query rate is high. With 1,000 items, exact `IndexFlatIP` gives:

1. **No recall loss.** Every query is ranked against all 1,000 vectors, so benchmark
   differences come from the model and ranking logic, not from index approximation.
2. **Simple reproducibility.** The index is a 3 MB file plus a 3 MB `.npy` matrix and a CSV
   catalogue, all checked into the submission. There is no database daemon to install.
3. **Sub-millisecond retrieval.** In the benchmark, retrieval is a rounding error next to
   image encoding (see the latency strip in the Benchmark view). An ANN index would
   optimise a component that is not the bottleneck.

Metadata (title, category, colour, gender) lives in `data/catalog.csv`, aligned by row
position with the FAISS index. The search engine re-validates that alignment on load
(sorted ids, matching lengths and dimensions) and excludes a catalogue sample itself from
its own results.

### When this choice should change

- **Catalogue above ~100k vectors, or higher query throughput** → move to FAISS HNSW
  (or IVF-PQ with a GPU), or a managed Qdrant collection; measure recall@5 against exact
  search before switching.
- **Frequent updates, deletes, metadata filters or multi-user access** → Qdrant or
  pgvector becomes the better fit, because filtering, persistence and concurrency come
  with the store instead of being hand-rolled.
- **Multiple modality queries (text + image)** → keep one shared embedding space (CLIP /
  SigLIP text tower already supports this) and store text vectors beside image vectors.

## 3. Serving and UI stack

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI + Uvicorn | Typed multipart upload and JSON responses, validation of `top_k` and `color_alpha`, automatic OpenAPI docs at `/docs`, easy to test with `TestClient` |
| Image decoding | Pillow + EXIF transpose | Applies camera orientation, composites transparency onto white, rejects oversized or unreadable files before encoding |
| Frontend | Vanilla HTML/CSS/JS, no build step | Full control over the editorial visual design; zero Node toolchain for reviewers; talks only to `/api/*` |
| Storage of uploads | In memory only | Uploaded queries are never written to disk or added to the catalogue |
| Persistence | Local files (`data/images`, `data/index`, `reports/benchmark.json`) | Reproducible, inspectable, no external services |

A Streamlit prototype is faster to assemble, but it hides layout control and makes it
harder to present the benchmark evidence and the search experience as one coherent
product. The static frontend is served directly by FastAPI, so there is still only one
process to start.

## 4. Summary

- **Model:** Marqo-FashionSigLIP (fashion-tuned, 768-d) over general OpenCLIP ViT-B/32,
  chosen on measured retrieval quality. Colour re-ranking was explored and rejected on
  evidence; it remains an optional switch.
- **Vector store:** FAISS `IndexFlatIP` for exact cosine top-k at a scale where exact
  search is both faster than an ANN index and free of recall loss. The upgrade path to
  HNSW/IVF-PQ, Qdrant or pgvector is documented and tied to concrete triggers.
