"""Retrieval evaluation helpers: exact ranking, hybrid reranking and IR metrics.

Relevance proxy
---------------
A catalogue item is treated as relevant to a query when both share the same
``article_type`` label (e.g. both are Shirts). The query item itself is always
excluded. This is an objective, reproducible proxy; it is not a human judgement
of style similarity.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def relevance_sets(catalog: pd.DataFrame) -> dict[int, set[int]]:
    """Map each row position to the positions of other items sharing its article_type."""
    groups: dict[str, list[int]] = defaultdict(list)
    for pos, article_type in enumerate(catalog["article_type"].astype(str)):
        groups[article_type].append(pos)
    return {
        pos: set(members) - {pos}
        for members in groups.values()
        for pos in members
    }


def ranking_metrics(ranked: Sequence[int], relevant: set[int], k: int = 5) -> dict[str, float]:
    """Precision@k, Recall@k, mAP@k and HitRate@k for one query."""
    top = list(ranked[:k])
    hits_at = [1 if pos in relevant else 0 for pos in top]
    hits = sum(hits_at)
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    reciprocal_sum = 0.0
    running = 0
    for rank, is_hit in enumerate(hits_at, start=1):
        if is_hit:
            running += 1
            reciprocal_sum += running / rank
    denominator = min(len(relevant), k)
    average_precision = reciprocal_sum / denominator if denominator else 0.0
    return {
        "precision_at_5": precision,
        "recall_at_5": recall,
        "map_at_5": average_precision,
        "hit_rate_at_5": 1.0 if hits > 0 else 0.0,
        "hits_at_5": float(hits),
    }


def aggregate(per_query: list[dict[str, float]]) -> dict[str, float]:
    keys = ["precision_at_5", "recall_at_5", "map_at_5", "hit_rate_at_5", "hits_at_5"]
    return {
        key: float(np.mean([row[key] for row in per_query])) if per_query else 0.0
        for key in keys
    }


def candidates_for_query(
    query_vector: np.ndarray,
    embeddings: np.ndarray,
    query_pos: int,
    n_candidates: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-N candidates for one query, excluding the query item."""
    similarities = embeddings @ query_vector
    similarities[query_pos] = -np.inf
    n_candidates = min(n_candidates, len(embeddings) - 1)
    if n_candidates < len(embeddings) - 1:
        unsorted = np.argpartition(-similarities, n_candidates - 1)[:n_candidates]
    else:
        unsorted = np.arange(len(embeddings))
    order = np.lexsort((unsorted, -similarities[unsorted]))
    chosen = unsorted[order]
    return chosen, similarities[chosen].astype(np.float32)


def rank_query(
    query_vector: np.ndarray,
    embeddings: np.ndarray,
    color_features: np.ndarray | None,
    query_color: np.ndarray | None,
    query_pos: int,
    *,
    top_k: int = 5,
    candidates: int = 50,
    color_alpha: float = 0.0,
) -> tuple[list[int], np.ndarray, dict[str, np.ndarray]]:
    """Return ranked positions, final scores and component scores for one query."""
    use_color = color_alpha > 0.0 and color_features is not None and query_color is not None
    fetch = candidates if use_color else top_k
    positions, visual = candidates_for_query(query_vector, embeddings, query_pos, fetch)
    if use_color:
        color = np.clip(color_features[positions] @ query_color, 0.0, 1.0)
        final = (1.0 - color_alpha) * visual + color_alpha * color
        order = np.lexsort((positions, -final))[:top_k]
        positions, visual, color, final = (
            positions[order],
            visual[order],
            color[order],
            final[order],
        )
    else:
        positions, visual, final = positions[:top_k], visual[:top_k], visual[:top_k]
        color = np.full(len(positions), np.nan, dtype=np.float32)
    components = {"visual": visual, "color": color, "final": final}
    return [int(p) for p in positions], final, components


def paired_bootstrap(
    baseline: Sequence[float],
    improved: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 123,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Paired bootstrap confidence interval for mean(improved - baseline)."""
    baseline_arr = np.asarray(baseline, dtype=np.float64)
    improved_arr = np.asarray(improved, dtype=np.float64)
    diffs = improved_arr - baseline_arr
    rng = np.random.default_rng(seed)
    n = len(diffs)
    samples = rng.integers(0, n, size=(n_resamples, n))
    means = diffs[samples].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return {
        "delta": float(diffs.mean()),
        "ci_low": float(np.quantile(means, tail)),
        "ci_high": float(np.quantile(means, 1.0 - tail)),
        "n_queries": int(n),
    }
