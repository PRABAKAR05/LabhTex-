"""Shared paths and model configuration for Tantu."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
INDEX_DIR = DATA_DIR / "index"
CATALOG_PATH = DATA_DIR / "catalog.csv"
MANIFEST_PATH = DATA_DIR / "manifest.json"
BENCHMARK_PATH = ROOT / "reports" / "benchmark.json"
DEV_RESULTS_PATH = ROOT / "reports" / "dev_sweep.json"

# Both models are loaded through open_clip. The default is the domain-tuned model;
# clip_vit_b32 is kept for the baseline side of the benchmark.
MODELS: dict[str, dict] = {
    "fashion_siglip": {
        "label": "Marqo-FashionSigLIP",
        "repo": "hf-hub:Marqo/marqo-fashionSigLIP",
        "dim": 768,
        "role": "improved",
        "notes": "SigLIP ViT-B/16 fine-tuned on fashion products (Marqo, Apache-2.0).",
    },
    "clip_vit_b32": {
        "label": "OpenCLIP ViT-B/32 (LAION-2B)",
        "repo": "hf-hub:laion/CLIP-ViT-B-32-laion2b-s34b-b79k",
        "dim": 512,
        "role": "baseline",
        "notes": "General-purpose image-text model; not specialised for fashion.",
    },
}

DEFAULT_MODEL = "fashion_siglip"
DEFAULT_TOP_K = 5
DEFAULT_CANDIDATES = 50

# Defaults selected on the 301-query dev split (see reports/dev_sweep.json):
# flip TTA on (dev P@5 0.7880 vs 0.7847 without) and colour weight 0.0, because every
# non-zero colour weight lowered dev P@5. Colour re-ranking stays available as an
# optional switch in the UI/API but is off by default.
DEFAULT_COLOR_ALPHA = 0.0
DEFAULT_FLIP_TTA = True

# Similarity = positive part of cosine similarity x 100. Both indexed and query vectors
# are L2-normalised, so FAISS inner product equals cosine similarity.
SIMILARITY_FLOOR = 0.0


def index_paths(model_key: str) -> dict[str, Path]:
    return {
        "faiss": INDEX_DIR / f"{model_key}.faiss",
        "embeddings": INDEX_DIR / f"{model_key}.npy",
        "meta": INDEX_DIR / f"{model_key}.json",
    }
