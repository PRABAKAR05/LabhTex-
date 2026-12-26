"""Foreground-weighted CIELAB colour descriptors for re-ranking.

The catalogue uses studio product shots. We estimate the background colour from a
thin border, keep pixels that differ clearly from it, and build a soft 3D histogram
in CIELAB (216 dimensions, L2-normalised). The descriptor is deliberately simple:
no segmentation model, no extra download, and it works on any centred product shot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .embeddings import load_rgb_image

LAB_BINS = 6
LAB_DIM = LAB_BINS**3
_WORK_SIDE = 192


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert float RGB in [0, 1] (N, 3) to CIELAB (D65)."""
    rgb = np.clip(rgb, 0.0, 1.0)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ matrix.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    epsilon = 216 / 24389
    kappa = 24389 / 27
    f = np.where(xyz > epsilon, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    lightness = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.stack([lightness, a, b], axis=1).astype(np.float32)


def _foreground_pixels(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return an (N, 3) array of likely foreground pixels from an RGB uint8 image."""
    height, width, _ = rgb.shape
    image = rgb.astype(np.float32) / 255.0
    border = max(2, int(round(min(height, width) * 0.035)))
    edges = np.concatenate(
        [
            image[:border].reshape(-1, 3),
            image[-border:].reshape(-1, 3),
            image[:, :border].reshape(-1, 3),
            image[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    )
    background = np.median(edges, axis=0)
    border_distance = np.linalg.norm(edges - background, axis=1)
    uniform_background = float(np.percentile(border_distance, 90)) < 0.12

    pixels = image.reshape(-1, 3)
    if not uniform_background:
        # Lifestyle / full-bleed photos: there is no reliable studio background,
        # so use the whole frame rather than trusting a fragile segmentation.
        return pixels, False

    distance = np.linalg.norm(image - background, axis=2)
    threshold = max(0.16, float(np.percentile(border_distance, 95)) + 0.07)
    mask = distance > threshold
    if float(mask.mean()) < 0.04:
        # Product is almost the same colour as the backdrop (e.g. white on white).
        # Lower the threshold once to recover shading before falling back to all pixels.
        mask = distance > 0.08
    if float(mask.mean()) < 0.02:
        return pixels, False
    return image[mask], True


def _soft_lab_histogram(lab: np.ndarray) -> np.ndarray:
    """Trilinear splatting into a 6x6x6 LAB histogram, L1 then L2 normalised."""
    low = np.array([0.0, -80.0, -80.0], dtype=np.float32)
    high = np.array([100.0, 80.0, 80.0], dtype=np.float32)
    scaled = (lab - low) / (high - low) * (LAB_BINS - 1)
    scaled = np.clip(scaled, 0.0, LAB_BINS - 1 - 1e-5)
    base = np.floor(scaled).astype(np.int32)
    frac = scaled - base

    histogram = np.zeros((LAB_BINS, LAB_BINS, LAB_BINS), dtype=np.float32)
    for dl in (0, 1):
        wl = frac[:, 0] if dl else 1.0 - frac[:, 0]
        il = base[:, 0] + dl
        for da in (0, 1):
            wa = frac[:, 1] if da else 1.0 - frac[:, 1]
            ia = base[:, 1] + da
            for db in (0, 1):
                wb = frac[:, 2] if db else 1.0 - frac[:, 2]
                ib = base[:, 2] + db
                np.add.at(histogram, (il, ia, ib), wl * wa * wb)

    histogram = histogram.reshape(-1)
    total = float(histogram.sum())
    if total > 0:
        histogram /= total
    norm = float(np.linalg.norm(histogram))
    if norm > 0:
        histogram /= norm
    return histogram.astype(np.float32)


def extract_color_descriptor(image: Image.Image) -> np.ndarray:
    """Return an L2-normalised 216-d colour descriptor for one PIL image."""
    image = load_rgb_image(image)
    image = image.copy()
    image.thumbnail((_WORK_SIDE, _WORK_SIDE), Image.Resampling.LANCZOS)
    rgb = np.asarray(image, dtype=np.uint8)
    pixels, _ = _foreground_pixels(rgb)
    lab = _rgb_to_lab(pixels)
    return _soft_lab_histogram(lab)


def extract_color_descriptors(sources: Sequence[str | Path | Image.Image]) -> np.ndarray:
    return np.stack([extract_color_descriptor(load_rgb_image(src)) for src in sources]).astype(
        np.float32
    )


def color_similarity(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Cosine similarity between L2-normalised colour descriptors."""
    return np.clip(candidates @ query, 0.0, 1.0)
