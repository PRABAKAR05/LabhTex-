"""Build the curated Tantu catalogue from the public Lamoda fashion subset.

Source : https://huggingface.co/datasets/PestoRosso/lamoda-fashion-product-images (MIT)
Parent : Fashion Product Images dataset (Param Aggarwal, Kaggle)

The script downloads three parquet shards, takes a deterministic, category-balanced
sample of 1,000 products, resizes each image so its longest edge is 720 px, and writes:
    data/images/<id>.jpg
    data/catalog.csv
    data/manifest.json

Run:
    python scripts/prepare_dataset.py
"""

from __future__ import annotations

import io
import json
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
IMAGE_DIR = ROOT / "data" / "images"
CATALOG_PATH = ROOT / "data" / "catalog.csv"
MANIFEST_PATH = ROOT / "data" / "manifest.json"

SEED = 42
SPLIT_SEED = 7
MAX_SIDE = 720
JPEG_QUALITY = 86

BASE_URL = (
    "https://huggingface.co/datasets/PestoRosso/lamoda-fashion-product-images/"
    "resolve/main/data/train_part_{index:04d}.parquet"
)

# Curated fashion catalogue: 690 apparel, 150 accessories, 160 footwear = 1,000.
QUOTAS: dict[str, int] = {
    # Apparel / textile-led categories
    "Tshirts": 150,
    "Shirts": 110,
    "Kurtas": 85,
    "Tops": 75,
    "Jeans": 40,
    "Trousers": 40,
    "Dresses": 34,
    "Shorts": 30,
    "Sweatshirts": 25,
    "Track Pants": 23,
    "Sarees": 22,
    "Kurtis": 13,
    "Jackets": 13,
    "Sweaters": 11,
    "Leggings": 10,
    "Skirts": 9,
    # Accessories
    "Handbags": 40,
    "Watches": 40,
    "Sunglasses": 25,
    "Backpacks": 15,
    "Wallets": 10,
    "Belts": 10,
    "Caps": 10,
    # Footwear
    "Casual Shoes": 50,
    "Sports Shoes": 45,
    "Heels": 25,
    "Sandals": 15,
    "Formal Shoes": 15,
    "Flats": 10,
}

TABULAR_COLUMNS = [
    "id",
    "gender",
    "master_category",
    "sub_category",
    "article_type",
    "base_color",
    "season",
    "year",
    "usage",
    "product_display_name",
    "width",
    "height",
]


def download_shards(n_shards: int = 3) -> list[Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(n_shards):
        path = RAW_DIR / f"lamoda-{index:04d}.parquet"
        if not path.exists() or path.stat().st_size < 100_000_000:
            url = BASE_URL.format(index=index)
            print(f"Downloading shard {index} -> {path.name}")
            urllib.request.urlretrieve(url, path)
        paths.append(path)
    return paths


def pick_ids(df: pd.DataFrame) -> list[int]:
    rng = np.random.default_rng(SEED)
    chosen: list[int] = []
    for article_type, quota in QUOTAS.items():
        pool = df.loc[df["article_type"] == article_type, "id"].sort_values().to_numpy()
        if len(pool) < quota:
            raise ValueError(f"Only {len(pool)} rows for {article_type}, need {quota}")
        chosen.extend(int(v) for v in rng.choice(pool, size=quota, replace=False))
    if len(set(chosen)) != sum(QUOTAS.values()):
        raise RuntimeError("Duplicate ids in curated sample")
    return sorted(chosen)


def assign_splits(catalog: pd.DataFrame) -> pd.DataFrame:
    """Stratified 30/70 dev/test split used only for benchmark tuning/reporting."""
    rng = np.random.default_rng(SPLIT_SEED)
    split = pd.Series(index=catalog.index, dtype="object")
    for _, group in catalog.groupby("article_type"):
        ids = group.sort_values("id").index.to_numpy()
        shuffled = rng.permutation(ids)
        n_dev = max(2, int(round(len(ids) * 0.30)))
        split.loc[shuffled[:n_dev]] = "dev"
        split.loc[shuffled[n_dev:]] = "test"
    catalog = catalog.copy()
    catalog["benchmark_split"] = split
    return catalog


def main() -> None:
    shards = download_shards()
    frames = [
        pq.read_table(path, columns=TABULAR_COLUMNS).to_pandas() for path in shards
    ]
    all_products = pd.concat(frames, ignore_index=True).drop_duplicates("id")
    all_products = all_products[all_products["product_display_name"].notna()]

    chosen_ids = pick_ids(all_products)
    wanted = set(chosen_ids)
    by_shard = []
    for path in shards:
        table = pq.read_table(path, columns=["id", "image"])
        ids = table["id"].to_pylist()
        mask = [pid in wanted for pid in ids]
        if any(mask):
            by_shard.append(table.filter(mask))

    import pyarrow as pa

    images_table = pa.concat_tables(by_shard).to_pandas()
    images_table = images_table.drop_duplicates("id").set_index("id")
    catalog = (
        all_products[all_products["id"].isin(wanted)]
        .set_index("id")
        .join(images_table)
        .reset_index()
    )
    catalog = assign_splits(catalog)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for old in IMAGE_DIR.glob("*.jpg"):
        old.unlink()

    records = []
    for row in catalog.itertuples(index=False):
        image = Image.open(io.BytesIO(row.image)).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        filename = f"{int(row.id)}.jpg"
        image.save(
            IMAGE_DIR / filename,
            "JPEG",
            quality=JPEG_QUALITY,
            optimize=True,
            progressive=True,
        )
        records.append(
            {
                "id": int(row.id),
                "filename": filename,
                "title": row.product_display_name.strip(),
                "gender": row.gender,
                "master_category": row.master_category,
                "sub_category": row.sub_category,
                "article_type": row.article_type,
                "base_color": row.base_color,
                "season": row.season,
                "usage": row.usage,
                "original_width": int(row.width),
                "original_height": int(row.height),
                "stored_width": image.width,
                "stored_height": image.height,
                "benchmark_split": row.benchmark_split,
                "source": "PestoRosso/lamoda-fashion-product-images",
            }
        )

    output = pd.DataFrame(records).sort_values(["master_category", "article_type", "id"])
    output.to_csv(CATALOG_PATH, index=False)

    manifest = {
        "dataset": "Lamoda high-resolution fashion subset (Fashion Product Images)",
        "source_url": "https://huggingface.co/datasets/PestoRosso/lamoda-fashion-product-images",
        "license": "MIT",
        "seed": SEED,
        "split_seed": SPLIT_SEED,
        "images": int(len(output)),
        "categories": int(output["article_type"].nunique()),
        "master_categories": dict(Counter(output["master_category"])),
        "colors": dict(Counter(output["base_color"]).most_common()),
        "article_types": dict(Counter(output["article_type"]).most_common()),
        "benchmark_split": dict(Counter(output["benchmark_split"])),
        "stored_max_side": MAX_SIDE,
        "jpeg_quality": JPEG_QUALITY,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in IMAGE_DIR.glob("*.jpg"))
    print(f"Wrote {len(output)} images ({total_bytes / 1_048_576:.1f} MB) to {IMAGE_DIR}")
    print(output["master_category"].value_counts().to_string())
    print(output["article_type"].value_counts().to_string())
    print(output["base_color"].value_counts().head(12).to_string())
    print(output["benchmark_split"].value_counts().to_string())


if __name__ == "__main__":
    main()
