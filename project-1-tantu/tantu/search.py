"""In-memory search engine: FAISS candidate retrieval + optional colour re-ranking."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import faiss
import numpy as np
import pandas as pd
from PIL import Image

from .color import color_similarity, extract_color_descriptor
from .config import (
    CATALOG_PATH,
    DEFAULT_CANDIDATES,
    DEFAULT_COLOR_ALPHA,
    DEFAULT_FLIP_TTA,
    DEFAULT_MODEL,
    DEFAULT_TOP_K,
    IMAGE_DIR,
    INDEX_DIR,
    SIMILARITY_FLOOR,
    index_paths,
)
from .embeddings import ImageEmbedder, l2_normalize, load_rgb_image


@dataclass
class SearchResult:
    rank: int
    id: int
    title: str
    filename: str
    article_type: str
    master_category: str
    base_color: str
    gender: str
    score: float  # final ranking score (visual cosine, or blended with colour)
    visual_score: float
    color_score: float | None


class SearchEngine:
    """Exact cosine retrieval with optional flip-TTA queries and colour re-ranking."""

    def __init__(self, model_key: str = DEFAULT_MODEL) -> None:
        self.model_key = model_key
        paths = index_paths(model_key)
        self.catalog = pd.read_csv(CATALOG_PATH)
        if list(self.catalog["id"]) != sorted(self.catalog["id"]):
            raise ValueError("data/catalog.csv must be sorted by id; rebuild with build_index.py")
        self.embeddings = np.load(paths["embeddings"]).astype(np.float32)
        self.index = faiss.read_index(str(paths["faiss"]))
        if self.index.ntotal != len(self.catalog) or len(self.embeddings) != len(self.catalog):
            raise ValueError("Index, embeddings and catalog are out of sync; rebuild the index")
        if self.index.d != self.embeddings.shape[1]:
            raise ValueError("FAISS dimension does not match embeddings")

        color_path = INDEX_DIR / "color_features.npy"
        self.color_features: np.ndarray | None = None
        if color_path.exists():
            features = np.load(color_path).astype(np.float32)
            if len(features) == len(self.catalog):
                self.color_features = features

        self.id_to_pos = {int(pid): pos for pos, pid in enumerate(self.catalog["id"])}
        self._embedder: ImageEmbedder | None = None

    @property
    def embedder(self) -> ImageEmbedder:
        if self._embedder is None:
            self._embedder = ImageEmbedder(self.model_key)
        return self._embedder

    @property
    def size(self) -> int:
        return len(self.catalog)

    def encode_query(self, image: Image.Image, flip_tta: bool = DEFAULT_FLIP_TTA) -> tuple[np.ndarray, float]:
        started = time.perf_counter()
        vector = self.embedder.encode_query(image, flip_tta=flip_tta)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return vector, elapsed_ms

    def search_vector(
        self,
        query_vector: np.ndarray,
        *,
        query_color: np.ndarray | None = None,
        top_k: int = DEFAULT_TOP_K,
        candidates: int = DEFAULT_CANDIDATES,
        color_alpha: float = DEFAULT_COLOR_ALPHA,
        exclude_ids: Iterable[int] = (),
    ) -> tuple[list[SearchResult], dict]:
        """Search by a pre-computed embedding. Returns ranked results and timings."""
        started = time.perf_counter()
        query_vector = l2_normalize(query_vector.reshape(1, -1))
        top_k = int(max(1, min(top_k, self.size - len(list(exclude_ids)))))
        excluded = {self.id_to_pos[int(pid)] for pid in exclude_ids if int(pid) in self.id_to_pos}

        use_color = (
            color_alpha > 0.0
            and query_color is not None
            and self.color_features is not None
        )
        if use_color:
            fetch = min(self.size, max(candidates, top_k) + len(excluded))
            scores, positions = self.index.search(query_vector, fetch)
            scores, positions = scores[0], positions[0]
            keep = [i for i, pos in enumerate(positions) if pos >= 0 and int(pos) not in excluded]
            scores, positions = scores[keep], positions[keep]
            visual = scores.astype(np.float32)
            color_scores = (
                color_similarity(np.asarray(query_color, dtype=np.float32), self.color_features[positions])
                if len(positions)
                else np.empty(0, dtype=np.float32)
            )
            blended = (1.0 - color_alpha) * visual + color_alpha * color_scores
            order = np.lexsort((positions, -blended))[:top_k]
            chosen_pos = positions[order]
            chosen_scores = blended[order]
            chosen_visual = visual[order]
            chosen_color: Sequence[float | None] = [float(v) for v in color_scores[order]]
        else:
            fetch = min(self.size, top_k + len(excluded))
            scores, positions = self.index.search(query_vector, fetch)
            scores, positions = scores[0], positions[0]
            keep = [i for i, pos in enumerate(positions) if pos >= 0 and int(pos) not in excluded]
            chosen_pos = positions[keep][:top_k]
            chosen_scores = scores[keep][:top_k].astype(np.float32)
            chosen_visual = chosen_scores
            chosen_color = [None] * len(chosen_pos)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        results: list[SearchResult] = []
        for rank, (pos, score, vis, col) in enumerate(
            zip(chosen_pos, chosen_scores, chosen_visual, chosen_color), start=1
        ):
            row = self.catalog.iloc[int(pos)]
            results.append(
                SearchResult(
                    rank=rank,
                    id=int(row["id"]),
                    title=str(row["title"]),
                    filename=str(row["filename"]),
                    article_type=str(row["article_type"]),
                    master_category=str(row["master_category"]),
                    base_color=str(row["base_color"]),
                    gender=str(row["gender"]),
                    score=float(max(SIMILARITY_FLOOR, score)),
                    visual_score=float(max(SIMILARITY_FLOOR, vis)),
                    color_score=None if col is None else float(np.clip(col, 0.0, 1.0)),
                )
            )
        timings = {
            "search_ms": round(elapsed_ms, 3),
            "candidates_scored": int(fetch),
            "used_color": bool(use_color),
        }
        return results, timings

    def search_image(
        self,
        image: Image.Image,
        *,
        top_k: int = DEFAULT_TOP_K,
        candidates: int = DEFAULT_CANDIDATES,
        color_alpha: float = DEFAULT_COLOR_ALPHA,
        flip_tta: bool = DEFAULT_FLIP_TTA,
        exclude_ids: Iterable[int] = (),
    ) -> tuple[list[SearchResult], dict]:
        image = load_rgb_image(image)
        query_vector, encode_ms = self.encode_query(image, flip_tta=flip_tta)
        query_color = extract_color_descriptor(image) if color_alpha > 0.0 else None
        results, timings = self.search_vector(
            query_vector,
            query_color=query_color,
            top_k=top_k,
            candidates=candidates,
            color_alpha=color_alpha,
            exclude_ids=exclude_ids,
        )
        timings["encode_ms"] = round(encode_ms, 2)
        timings["total_ms"] = round(encode_ms + timings["search_ms"], 2)
        return results, timings

    def search_catalog_id(
        self,
        product_id: int,
        *,
        top_k: int = DEFAULT_TOP_K,
        candidates: int = DEFAULT_CANDIDATES,
        color_alpha: float = DEFAULT_COLOR_ALPHA,
        flip_tta: bool = DEFAULT_FLIP_TTA,
    ) -> tuple[list[SearchResult], dict]:
        """Run a query using a catalogue image, excluding the exact item itself."""
        matches = self.catalog.index[self.catalog["id"] == int(product_id)]
        if len(matches) == 0:
            raise KeyError(f"Unknown catalogue id {product_id}")
        row = self.catalog.iloc[int(matches[0])]
        image = load_rgb_image(IMAGE_DIR / row["filename"])
        return self.search_image(
            image,
            top_k=top_k,
            candidates=candidates,
            color_alpha=color_alpha,
            flip_tta=flip_tta,
            exclude_ids=[int(product_id)],
        )

    def result_to_dict(self, result: SearchResult) -> dict:
        return asdict(result)
