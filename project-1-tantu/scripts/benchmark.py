"""Benchmark baseline vs improved retrieval on held-out catalogue queries.

Protocol
--------
* Relevance proxy: same ``article_type`` as the query (the query itself excluded).
* Dev split (30%, 301 items): choose flip-TTA and colour-rerank weight.
* Test split (70%, 699 items): report final numbers once; test queries are never
  used to choose hyper-parameters.
* Baseline : OpenCLIP ViT-B/32 (general), exact cosine, top-5.
* Final    : Marqo-FashionSigLIP + the query-side setting selected on dev
             (flip TTA and colour weight; colour re-ranking was tested and rejected).
* Ablations: general CLIP + flip, FashionSigLIP single view, and colour re-ranking at 15%.

Run (after scripts/build_index.py):
    python scripts/benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import faiss
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from tantu.config import (
    BENCHMARK_PATH,
    CATALOG_PATH,
    DATA_DIR,
    DEV_RESULTS_PATH,
    IMAGE_DIR,
    INDEX_DIR,
    MODELS,
    ROOT as PROJECT_ROOT,
    index_paths,
)
from tantu.embeddings import ImageEmbedder, l2_normalize, load_rgb_image
from tantu.evaluation import (
    aggregate,
    paired_bootstrap,
    rank_query,
    ranking_metrics,
    relevance_sets,
)

ALPHAS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
CANDIDATES = 50
TOP_K = 5
BOOTSTRAP_RESAMPLES = 2000
LATENCY_REPEATS = 200
ENCODE_REPEATS = 6
METRIC_KEYS = ["precision_at_5", "recall_at_5", "map_at_5", "hit_rate_at_5"]


def rounded(metrics: dict[str, float], digits: int = 4) -> dict[str, float]:
    return {key: round(float(metrics[key]), digits) for key in METRIC_KEYS}


def load_resources(catalog: pd.DataFrame) -> dict:
    resources: dict = {"catalog": catalog, "models": {}, "color": None}
    color_path = INDEX_DIR / "color_features.npy"
    if color_path.exists():
        resources["color"] = np.load(color_path).astype(np.float32)
    for model_key in MODELS:
        paths = index_paths(model_key)
        if not paths["embeddings"].exists():
            raise FileNotFoundError(
                f"Missing {paths['embeddings']}. Run: python scripts/build_index.py"
            )
        resources["models"][model_key] = {
            "embeddings": np.load(paths["embeddings"]).astype(np.float32),
            "index": faiss.read_index(str(paths["faiss"])),
            "tta": None,
            "embedder": None,
        }
    return resources


def ensure_tta(resources: dict, model_key: str, images: list) -> np.ndarray:
    """Compute query embeddings with horizontal-flip TTA for every catalogue image."""
    entry = resources["models"][model_key]
    if entry["tta"] is None:
        print(f"[{model_key}] encoding flipped query views for {len(images)} images")
        if entry["embedder"] is None:
            entry["embedder"] = ImageEmbedder(model_key)
        started = time.time()
        flipped = [image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for image in images]
        # The stored embeddings are already the normalised original views, so only the
        # mirrored views need inference. Average-then-normalise == encode_images(flip_tta=True).
        with tqdm(total=len(images), desc=f"Flip TTA {model_key}", unit="img") as bar:
            flip_embeddings = entry["embedder"].encode_images(
                flipped, batch_size=32, flip_tta=False, progress=bar
            )
        entry["tta"] = l2_normalize(entry["embeddings"] + flip_embeddings)
        print(f"[{model_key}] TTA views ready in {time.time() - started:.1f}s")
    return entry["tta"]


def evaluate_config(
    resources: dict,
    query_positions: np.ndarray,
    relevant: dict[int, set[int]],
    *,
    model_key: str,
    flip_tta: bool,
    color_alpha: float,
    candidates: int,
    collect_rankings: bool = False,
) -> tuple[dict[str, float], list[dict[str, float]], list[dict] | None]:
    entry = resources["models"][model_key]
    query_matrix = entry["tta"] if flip_tta else entry["embeddings"]
    embeddings = entry["embeddings"]
    color = resources["color"]
    per_query: list[dict[str, float]] = []
    rankings: list[dict] | None = [] if collect_rankings else None
    n_candidates = candidates if color_alpha > 0 else TOP_K
    for query_pos in query_positions:
        query_pos = int(query_pos)
        positions, final_scores, components = rank_query(
            query_matrix[query_pos],
            embeddings,
            color,
            color[query_pos] if color is not None else None,
            query_pos,
            top_k=TOP_K,
            candidates=n_candidates,
            color_alpha=color_alpha,
        )
        per_query.append(ranking_metrics(positions, relevant[query_pos], k=TOP_K))
        if rankings is not None:
            rankings.append(
                {
                    "query_pos": query_pos,
                    "positions": positions,
                    "final": final_scores,
                    "visual": components["visual"],
                    "color": components["color"],
                }
            )
    return aggregate(per_query), per_query, rankings


def measure_latency(resources: dict, images: list, query_positions: np.ndarray) -> dict:
    """Measure single-query CPU latency (median) for each model/view and retrieval path."""
    sample_pos = [int(p) for p in query_positions[:ENCODE_REPEATS]]
    latency: dict = {"encode_ms": {}, "search_ms": {}}
    for model_key in MODELS:
        entry = resources["models"][model_key]
        if entry["embedder"] is None:
            entry["embedder"] = ImageEmbedder(model_key)
        embedder: ImageEmbedder = entry["embedder"]
        sample_images = [images[p] for p in sample_pos]
        embedder.encode_query(sample_images[0], flip_tta=False)  # warm-up
        for flip_tta in (False, True):
            times = []
            for image in sample_images:
                started = time.perf_counter()
                embedder.encode_query(image, flip_tta=flip_tta)
                times.append((time.perf_counter() - started) * 1000.0)
            latency["encode_ms"][f"{model_key}:flip={int(flip_tta)}"] = round(
                float(np.median(times)), 2
            )

    reference_pos = int(query_positions[0])
    for model_key, entry in resources["models"].items():
        index: faiss.Index = entry["index"]
        vector = entry["embeddings"][reference_pos].reshape(1, -1)
        color = resources["color"]
        query_color = color[reference_pos] if color is not None else None
        # Baseline: top-5 exact search.
        index.search(vector, TOP_K)
        times = []
        for _ in range(LATENCY_REPEATS):
            started = time.perf_counter()
            index.search(vector, TOP_K)
            times.append((time.perf_counter() - started) * 1000.0)
        latency["search_ms"][f"{model_key}:top5"] = round(float(np.median(times)), 3)
        # Optional colour path: top-50 search followed by blending (15% shown as a
        # representative weight; the default configuration does not use this path).
        if color is not None and query_color is not None:
            def hybrid_once() -> None:
                scores, positions = index.search(vector, CANDIDATES)
                positions = positions[0]
                color_scores = np.clip(color[positions] @ query_color, 0.0, 1.0)
                blended = 0.85 * scores[0] + 0.15 * color_scores
                np.lexsort((positions, -blended))[:TOP_K]

            hybrid_once()
            times = []
            for _ in range(LATENCY_REPEATS):
                started = time.perf_counter()
                hybrid_once()
                times.append((time.perf_counter() - started) * 1000.0)
            latency["search_ms"][f"{model_key}:hybrid50"] = round(float(np.median(times)), 3)
    return latency


def build_examples(
    catalog: pd.DataFrame,
    test_positions: np.ndarray,
    relevant: dict[int, set[int]],
    baseline_rankings: list[dict],
    improved_rankings: list[dict],
    baseline_per_query: list[dict],
    improved_per_query: list[dict],
    preferred_types: tuple[str, ...] = ("Tshirts", "Kurtas", "Shirts", "Sarees", "Dresses", "Tops"),
    max_examples: int = 3,
) -> list[dict]:
    """Select clear, test-split examples where the improved ranking fixes misses."""

    def result_rows(ranking: dict, query_pos: int) -> list[dict]:
        rows = []
        for offset, pos in enumerate(ranking["positions"]):
            row = catalog.iloc[int(pos)]
            rows.append(
                {
                    "id": int(row["id"]),
                    "title": str(row["title"]),
                    "article_type": str(row["article_type"]),
                    "base_color": str(row["base_color"]),
                    "filename": str(row["filename"]),
                    "score_pct": round(float(max(0.0, ranking["final"][offset])) * 100.0, 1),
                    "visual_pct": round(float(max(0.0, ranking["visual"][offset])) * 100.0, 1),
                    "relevant": bool(int(pos) in relevant[query_pos]),
                }
            )
        return rows

    candidates = []
    for i, query_pos in enumerate(test_positions):
        query_pos = int(query_pos)
        base_hits = int(baseline_per_query[i]["hits_at_5"])
        imp_hits = int(improved_per_query[i]["hits_at_5"])
        delta = imp_hits - base_hits
        row = catalog.iloc[query_pos]
        if delta < 2 or imp_hits < 4:
            continue
        if row["master_category"] != "Apparel":
            continue
        # Prefer colourful queries and larger fixes.
        colour_bonus = 1.0 if str(row["base_color"]) not in {"Black", "White", "Grey", "Silver"} else 0.0
        type_bonus = 2.0 if str(row["article_type"]) in preferred_types else 0.0
        candidates.append((delta + colour_bonus + type_bonus, delta, query_pos, i))
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))

    examples = []
    used_types: set[str] = set()
    for _, delta, query_pos, i in candidates:
        row = catalog.iloc[query_pos]
        article_type = str(row["article_type"])
        if article_type in used_types and len(examples) < 2:
            continue
        used_types.add(article_type)
        examples.append(
            {
                "query": {
                    "id": int(row["id"]),
                    "title": str(row["title"]),
                    "article_type": article_type,
                    "base_color": str(row["base_color"]),
                    "filename": str(row["filename"]),
                },
                "baseline": {
                    "hits_at_5": int(baseline_per_query[i]["hits_at_5"]),
                    "precision_at_5": round(float(baseline_per_query[i]["precision_at_5"]), 2),
                    "results": result_rows(baseline_rankings[i], query_pos),
                },
                "improved": {
                    "hits_at_5": int(improved_per_query[i]["hits_at_5"]),
                    "precision_at_5": round(float(improved_per_query[i]["precision_at_5"]), 2),
                    "results": result_rows(improved_rankings[i], query_pos),
                },
                "extra_hits": int(improved_per_query[i]["hits_at_5"])
                - int(baseline_per_query[i]["hits_at_5"]),
            }
        )
        if len(examples) >= max_examples:
            break
    return examples


def main() -> None:
    started_at = time.time()
    catalog = pd.read_csv(CATALOG_PATH)
    if list(catalog["id"]) != sorted(catalog["id"]):
        raise ValueError("Catalog must be sorted by id (run scripts/build_index.py)")
    resources = load_resources(catalog)
    images = [load_rgb_image(IMAGE_DIR / name) for name in catalog["filename"]]
    relevant = relevance_sets(catalog)
    dev_positions = np.flatnonzero((catalog["benchmark_split"] == "dev").to_numpy())
    test_positions = np.flatnonzero((catalog["benchmark_split"] == "test").to_numpy())
    print(f"Dev queries: {len(dev_positions)} | Test queries: {len(test_positions)}")

    # Flip-TTA views are needed for both models (ablation).
    for model_key in MODELS:
        ensure_tta(resources, model_key, images)

    # ---- Dev sweep: select flip TTA and colour alpha -------------------------
    sweep = []
    for flip_tta in (False, True):
        for alpha in ALPHAS:
            metrics, _, _ = evaluate_config(
                resources,
                dev_positions,
                relevant,
                model_key="fashion_siglip",
                flip_tta=flip_tta,
                color_alpha=alpha,
                candidates=CANDIDATES,
            )
            sweep.append(
                {
                    "flip_tta": bool(flip_tta),
                    "color_alpha": float(alpha),
                    "candidates": CANDIDATES if alpha > 0 else TOP_K,
                    **rounded(metrics),
                }
            )
            print(
                f"[dev] fashion_siglip flip={flip_tta!s:<5} alpha={alpha:.2f} "
                f"P@5={metrics['precision_at_5']:.4f} mAP@5={metrics['map_at_5']:.4f}"
            )
    # Highest P@5, then mAP@5; ties go to the simpler configuration.
    selected = sorted(
        sweep,
        key=lambda row: (
            -row["precision_at_5"],
            -row["map_at_5"],
            row["flip_tta"],
            row["color_alpha"],
        ),
    )[0]
    selected_flip = bool(selected["flip_tta"])
    selected_alpha = float(selected["color_alpha"])
    print(
        f"Selected on dev: flip_tta={selected_flip}, color_alpha={selected_alpha:.2f}, "
        f"P@5={selected['precision_at_5']:.4f}"
    )

    # ---- Test-split configurations -------------------------------------------
    config_specs = [
        {
            "id": "baseline",
            "section": "main",
            "name": "General CLIP, cosine top-5",
            "short_name": "Baseline",
            "description": "OpenCLIP ViT-B/32 (LAION-2B), centre crop, single view, exact cosine search.",
            "model_key": "clip_vit_b32",
            "flip_tta": False,
            "color_alpha": 0.0,
            "candidates": TOP_K,
        },
        {
            "id": "general_clip_flip",
            "section": "ablation",
            "name": "+ Flip TTA only",
            "short_name": "CLIP + flip",
            "description": "Same general CLIP model; average the embeddings of the query and its horizontal mirror.",
            "model_key": "clip_vit_b32",
            "flip_tta": True,
            "color_alpha": 0.0,
            "candidates": TOP_K,
        },
        {
            "id": "fashion_siglip",
            "section": "ablation",
            "name": "+ Fashion-tuned backbone only",
            "short_name": "FashionSigLIP",
            "description": "Swap the general backbone for Marqo-FashionSigLIP; single view, cosine top-5.",
            "model_key": "fashion_siglip",
            "flip_tta": False,
            "color_alpha": 0.0,
            "candidates": TOP_K,
        },
        {
            "id": "fashion_siglip_flip",
            "section": "ablation",
            "name": "+ Flip TTA",
            "short_name": "FashionSigLIP + flip",
            "description": "Fashion-tuned backbone with query-side horizontal-flip test-time augmentation.",
            "model_key": "fashion_siglip",
            "flip_tta": True,
            "color_alpha": 0.0,
            "candidates": TOP_K,
        },
        {
            "id": "colour_rerank",
            "section": "ablation",
            "name": "FashionSigLIP + colour re-rank at 15%",
            "short_name": "FashionSigLIP + colour 15%",
            "description": (
                "Adds foreground-CIELAB colour re-ranking of the top-50 candidates at 15% weight "
                "on top of the selected flip-TTA setting; tested as a candidate improvement."
            ),
            "model_key": "fashion_siglip",
            "flip_tta": selected_flip,
            "color_alpha": 0.15,
            "candidates": CANDIDATES,
        },
        {
            "id": "improved",
            "section": "main",
            "name": "Improved",
            "short_name": "Improved",
            "description": "",
            "model_key": "fashion_siglip",
            "flip_tta": selected_flip,
            "color_alpha": selected_alpha,
            "candidates": CANDIDATES if selected_alpha > 0 else TOP_K,
        },
    ]

    # Human-readable name for the final system, driven by what the dev split selected.
    improved_label = "FashionSigLIP only"
    improved_changes = ["Marqo-FashionSigLIP backbone"]
    if selected_flip:
        improved_label = "FashionSigLIP + flip TTA"
        improved_changes.append("flip test-time augmentation")
    if selected_alpha > 0:
        alpha_label = f"colour re-rank {int(round(selected_alpha * 100))}%"
        improved_label = f"FashionSigLIP{(' + flip TTA' if selected_flip else '')} + {alpha_label}"
        improved_changes.append(alpha_label + " of the top 50")
    final_spec = next(spec for spec in config_specs if spec["id"] == "improved")
    final_spec["name"] = improved_label
    final_spec["description"] = (
        "Selected on the dev split: " + ", ".join(improved_changes) + "."
        + (
            " Colour re-ranking was explored but every non-zero weight lowered dev Precision@5,"
            " so the final system leaves it off (the UI keeps it as an optional switch)."
            if selected_alpha == 0
            else ""
        )
    )

    def config_signature(spec: dict) -> tuple:
        return (
            spec["model_key"],
            bool(spec["flip_tta"]),
            round(float(spec["color_alpha"]), 4),
            int(spec["candidates"]) if float(spec["color_alpha"]) > 0 else TOP_K,
        )

    # Ablation rows: drop any row that is identical to the final configuration.
    ablation_order = []
    final_signature = config_signature(final_spec)
    for cid in [
        "baseline",
        "general_clip_flip",
        "fashion_siglip",
        "fashion_siglip_flip",
        "colour_rerank",
        "improved",
    ]:
        spec = next(s for s in config_specs if s["id"] == cid)
        if cid != "improved" and config_signature(spec) == final_signature:
            continue
        ablation_order.append(cid)

    latency = measure_latency(resources, images, test_positions)
    print("Latency (ms):", json.dumps(latency))

    configs: dict[str, dict] = {}
    per_query_store: dict[str, list[dict[str, float]]] = {}
    ranking_store: dict[str, list[dict]] = {}
    for spec in config_specs:
        metrics, per_query, rankings = evaluate_config(
            resources,
            test_positions,
            relevant,
            model_key=spec["model_key"],
            flip_tta=spec["flip_tta"],
            color_alpha=spec["color_alpha"],
            candidates=spec["candidates"],
            collect_rankings=spec["id"] in {"baseline", "improved"},
        )
        per_query_store[spec["id"]] = per_query
        if rankings is not None:
            ranking_store[spec["id"]] = rankings
        encode_ms = latency["encode_ms"][
            f"{spec['model_key']}:flip={int(spec['flip_tta'])}"
        ]
        if spec["color_alpha"] > 0:
            search_ms = latency["search_ms"][f"{spec['model_key']}:hybrid50"]
        else:
            search_ms = latency["search_ms"][f"{spec['model_key']}:top5"]
        configs[spec["id"]] = {
            **spec,
            "model_label": MODELS[spec["model_key"]]["label"],
            "metrics": rounded(metrics),
            "latency_ms": {
                "encode": encode_ms,
                "search": search_ms,
                "total": round(encode_ms + search_ms, 2),
                "index_encoding": "n/a (measured live, single query, CPU)",
            },
        }
        print(
            f"[test] {spec['id']:<22} P@5={metrics['precision_at_5']:.4f} "
            f"R@5={metrics['recall_at_5']:.4f} mAP@5={metrics['map_at_5']:.4f} "
            f"Hit@5={metrics['hit_rate_at_5']:.4f}"
        )

    baseline_metrics = configs["baseline"]["metrics"]
    improved_metrics = configs["improved"]["metrics"]
    delta = {
        key: round(improved_metrics[key] - baseline_metrics[key], 4) for key in METRIC_KEYS
    }
    rel_delta = {
        key: round(
            100.0 * (improved_metrics[key] - baseline_metrics[key]) / baseline_metrics[key], 1
        )
        for key in METRIC_KEYS
    }
    bootstrap = {}
    for key in ("precision_at_5", "map_at_5"):
        baseline_values = [row[key] for row in per_query_store["baseline"]]
        improved_values = [row[key] for row in per_query_store["improved"]]
        bootstrap[key] = paired_bootstrap(
            baseline_values,
            improved_values,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=123,
        )
        bootstrap[key] = {k: round(float(v), 4) for k, v in bootstrap[key].items()}

    # Per-category breakdown on the test split.
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, pos in enumerate(test_positions):
        grouped[str(catalog.iloc[int(pos)]["article_type"])].append(index)
    per_category = []
    for article_type, indices in grouped.items():
        base_agg = aggregate([per_query_store["baseline"][i] for i in indices])
        imp_agg = aggregate([per_query_store["improved"][i] for i in indices])
        per_category.append(
            {
                "article_type": article_type,
                "queries": len(indices),
                "baseline": {
                    "precision_at_5": round(base_agg["precision_at_5"], 4),
                    "map_at_5": round(base_agg["map_at_5"], 4),
                },
                "improved": {
                    "precision_at_5": round(imp_agg["precision_at_5"], 4),
                    "map_at_5": round(imp_agg["map_at_5"], 4),
                },
                "delta_precision_at_5": round(
                    imp_agg["precision_at_5"] - base_agg["precision_at_5"], 4
                ),
            }
        )
    per_category.sort(key=lambda row: (-row["queries"], row["article_type"]))

    examples = build_examples(
        catalog,
        test_positions,
        relevant,
        ranking_store["baseline"],
        ranking_store["improved"],
        per_query_store["baseline"],
        per_query_store["improved"],
    )

    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": "CPU",
            "faiss": faiss.__version__,
        },
        "dataset": {
            "name": "Lamoda high-resolution fashion subset (Fashion Product Images)",
            "license": "MIT",
            "catalog_size": int(len(catalog)),
            "categories": int(catalog["article_type"].nunique()),
            "queries_total": int(len(catalog)),
            "dev_queries": int(len(dev_positions)),
            "test_queries": int(len(test_positions)),
            "relevance_definition": "same article_type (query excluded)",
            "master_categories": manifest["master_categories"],
        },
        "protocol": {
            "dev_split": "30% stratified by article_type",
            "test_split": "70% stratified by article_type",
            "selection_rule": (
                "Pick flip-TTA on/off and colour alpha from the dev grid by highest P@5, "
                "then mAP@5; exact ties go to the simpler option (no flip, smaller alpha)."
            ),
            "top_k": TOP_K,
            "candidates_for_rerank": CANDIDATES,
            "alphas_swept": ALPHAS,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "test_split_used_for_tuning": False,
        },
        "dev_selection": {
            "selected": {
                "flip_tta": selected_flip,
                "color_alpha": selected_alpha,
                "candidates": CANDIDATES if selected_alpha > 0 else TOP_K,
            },
            "sweep": sweep,
        },
        "configs": configs,
        "ablation_order": ablation_order,
        "improved_label": improved_label,
        "comparison": {
            "baseline": baseline_metrics,
            "improved": improved_metrics,
            "delta": delta,
            "relative_delta_pct": rel_delta,
            "bootstrap_95ci": bootstrap,
        },
        "per_category": per_category,
        "examples": examples,
        "latency_ms": latency,
        "notes": [
            "Relevance is a label proxy (same article_type), not a human style judgement.",
            "Scores shown in the app are positive cosine similarity x 100 for the final ranking score.",
            "Colour re-ranking, when enabled, only reorders the top-50 candidates returned by FAISS.",
            "Only improvements that raise dev Precision@5 are kept in the final system; colour re-ranking was explored and is off by default unless the dev sweep selected it.",
            "Latency is a single-query CPU median (200 retrieval repeats, 6 encoding repeats) and varies by machine.",
        ],
        "runtime_seconds": round(time.time() - started_at, 1),
    }

    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    DEV_RESULTS_PATH.write_text(
        json.dumps({"selected": report["dev_selection"]["selected"], "sweep": sweep}, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {BENCHMARK_PATH}")
    print("Baseline:", baseline_metrics)
    print("Improved:", improved_metrics)
    print("Delta   :", delta)
    print("Bootstrap:", bootstrap)
    print(f"Examples: {len(examples)}")
    print(f"Total benchmark time: {time.time() - started_at:.1f}s")


if __name__ == "__main__":
    main()
