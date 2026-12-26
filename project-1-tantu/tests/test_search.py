from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from tantu.color import extract_color_descriptor
from tantu.config import CATALOG_PATH, DATA_DIR, DEFAULT_MODEL, IMAGE_DIR, INDEX_DIR
from tantu.search import SearchEngine

ROOT = Path(__file__).resolve().parents[1]


def test_curated_catalogue_and_artifacts_exist():
    catalog = pd.read_csv(CATALOG_PATH)
    assert 500 <= len(catalog) <= 1000
    assert list(catalog["id"]) == sorted(catalog["id"])
    assert catalog["filename"].is_unique
    assert catalog["article_type"].nunique() >= 20
    assert all((IMAGE_DIR / name).exists() for name in catalog["filename"])
    assert (INDEX_DIR / f"{DEFAULT_MODEL}.faiss").exists()
    assert (INDEX_DIR / "color_features.npy").exists()


def test_embeddings_and_index_are_aligned():
    catalog = pd.read_csv(CATALOG_PATH)
    embeddings = np.load(INDEX_DIR / f"{DEFAULT_MODEL}.npy")
    colors = np.load(INDEX_DIR / "color_features.npy")
    assert embeddings.shape == (len(catalog), 768)
    assert colors.shape == (len(catalog), 216)
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    color_norms = np.linalg.norm(colors, axis=1)
    assert np.allclose(color_norms, 1.0, atol=1e-4)


def test_color_descriptor_prefers_same_colour():
    def swatch(rgb):
        image = Image.new("RGB", (240, 320), (244, 244, 242))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((60, 50, 180, 270), radius=24, fill=rgb)
        return image

    red = extract_color_descriptor(swatch((190, 40, 35)))
    red_again = extract_color_descriptor(swatch((192, 38, 38)))
    blue = extract_color_descriptor(swatch((30, 60, 180)))
    green = extract_color_descriptor(swatch((40, 140, 60)))
    # Two almost identical reds can straddle a soft histogram bin edge, so the cosine
    # is close to 1 rather than exactly 1; different hues must be far apart.
    same = float(red @ red_again)
    assert 0.95 <= same <= 1.0 + 1e-6
    assert same > float(red @ blue) + 0.5
    assert same > float(red @ green) + 0.5
    assert float(blue @ green) < 0.5


def test_search_returns_five_ranked_neighbours_and_excludes_sample():
    engine = SearchEngine(DEFAULT_MODEL)
    assert engine.size == 1000
    results, timings = engine.search_catalog_id(
        52883, top_k=5, color_alpha=0.15, flip_tta=True
    )
    assert len(results) == 5
    assert [r.rank for r in results] == [1, 2, 3, 4, 5]
    assert all(r.id != 52883 for r in results)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert all(r.color_score is not None and 0.0 <= r.color_score <= 1.0 for r in results)
    assert timings["used_color"] is True
    assert timings["total_ms"] > 0


def test_visual_only_mode_has_no_color_component():
    engine = SearchEngine(DEFAULT_MODEL)
    results, timings = engine.search_catalog_id(
        52883, top_k=5, color_alpha=0.0, flip_tta=False
    )
    assert len(results) == 5
    assert timings["used_color"] is False
    assert all(r.color_score is None for r in results)
    assert all(np.isclose(r.score, r.visual_score) for r in results)
