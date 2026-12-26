"""Generate embeddings, colour descriptors and FAISS indexes for the catalogue.

Usage:
    python scripts/build_index.py                      # both models (app + baseline)
    python scripts/build_index.py --models fashion_siglip

Outputs (data/index):
    <model>.npy        float32, L2-normalised embeddings (N x D)
    <model>.faiss      FAISS IndexFlatIP over the same embeddings (cosine similarity)
    <model>.json       build metadata
    color_features.npy L2-normalised 216-d CIELAB histograms (N x 216)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import faiss
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from tantu.color import extract_color_descriptors
from tantu.config import CATALOG_PATH, DEFAULT_MODEL, IMAGE_DIR, INDEX_DIR, MODELS, index_paths
from tantu.embeddings import ImageEmbedder, load_rgb_image


def build_for_model(catalog: pd.DataFrame, model_key: str, batch_size: int) -> None:
    spec = MODELS[model_key]
    paths = index_paths(model_key)
    paths["faiss"].parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[{model_key}] loading {spec['repo']}")
    started = time.time()
    embedder = ImageEmbedder(model_key)
    images = [load_rgb_image(IMAGE_DIR / name) for name in catalog["filename"]]
    with tqdm(total=len(images), desc=f"Embedding {spec['label']}", unit="img") as bar:
        embeddings = embedder.encode_images(images, batch_size=batch_size, progress=bar)
    if embeddings.shape != (len(catalog), spec["dim"]):
        raise RuntimeError(f"Unexpected embedding shape {embeddings.shape}")

    np.save(paths["embeddings"], embeddings.astype(np.float32))
    index = faiss.IndexFlatIP(spec["dim"])
    index.add(embeddings.astype(np.float32))
    faiss.write_index(index, str(paths["faiss"]))

    elapsed = time.time() - started
    meta = {
        "model_key": model_key,
        "label": spec["label"],
        "repo": spec["repo"],
        "role": spec["role"],
        "dimension": spec["dim"],
        "count": int(index.ntotal),
        "metric": "cosine (inner product on L2-normalised vectors)",
        "index_type": "IndexFlatIP (exact, brute-force)",
        "catalog_order": "data/catalog.csv sorted by id",
        "device": embedder.device,
        "torch": torch.__version__,
        "seconds": round(elapsed, 1),
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[{model_key}] saved {index.ntotal} vectors x {spec['dim']}d "
        f"in {elapsed:.1f}s ({elapsed / len(images):.3f}s/image)"
    )


def build_color_features(catalog: pd.DataFrame) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[color] extracting foreground CIELAB histograms")
    started = time.time()
    features = extract_color_descriptors(
        [IMAGE_DIR / name for name in catalog["filename"]]
    )
    if features.shape != (len(catalog), 216):
        raise RuntimeError(f"Unexpected colour feature shape {features.shape}")
    np.save(INDEX_DIR / "color_features.npy", features.astype(np.float32))
    print(f"[color] saved {features.shape} in {time.time() - started:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["fashion_siglip", "clip_vit_b32"],
        choices=sorted(MODELS),
        help="Models to index. Default: both (app model + baseline).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--skip-color", action="store_true")
    args = parser.parse_args()

    catalog = pd.read_csv(CATALOG_PATH).sort_values("id").reset_index(drop=True)
    catalog.to_csv(CATALOG_PATH, index=False)
    missing = [name for name in catalog["filename"] if not (IMAGE_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")

    if not args.skip_color:
        build_color_features(catalog)
    for model_key in args.models:
        build_for_model(catalog, model_key, args.batch_size)
    print(f"\nDone. Default model: {DEFAULT_MODEL}. Indexes in {INDEX_DIR}")


if __name__ == "__main__":
    main()
