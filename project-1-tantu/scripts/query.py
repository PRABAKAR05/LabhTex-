"""Command-line search (the web UI is the main interface).

Examples:
    python scripts/query.py --image path/to/photo.jpg
    python scripts/query.py --sample-id 52883 --top-k 5
    python scripts/query.py --image shirt.png --no-flip --color-alpha 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tantu.config import (  # noqa: E402
    DEFAULT_COLOR_ALPHA,
    DEFAULT_FLIP_TTA,
    DEFAULT_MODEL,
    DEFAULT_TOP_K,
)
from tantu.embeddings import load_rgb_image  # noqa: E402
from tantu.search import SearchEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the Tantu fashion archive.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Path to a local query image")
    source.add_argument("--sample-id", type=int, help="Catalogue id to use as the query")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--color-alpha", type=float, default=DEFAULT_COLOR_ALPHA)
    parser.add_argument("--no-flip", action="store_true", help="Disable flip TTA")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    if not 0.0 <= args.color_alpha <= 0.5:
        parser.error("--color-alpha must be between 0 and 0.5")
    if not 1 <= args.top_k <= 20:
        parser.error("--top-k must be between 1 and 20")

    engine = SearchEngine(DEFAULT_MODEL)
    flip_tta = DEFAULT_FLIP_TTA and not args.no_flip
    try:
        if args.sample_id is not None:
            query_label = f"catalogue sample {args.sample_id}"
            results, timings = engine.search_catalog_id(
                args.sample_id,
                top_k=args.top_k,
                color_alpha=args.color_alpha,
                flip_tta=flip_tta,
            )
        else:
            query_label = str(args.image)
            image = load_rgb_image(args.image)
            results, timings = engine.search_image(
                image,
                top_k=args.top_k,
                color_alpha=args.color_alpha,
                flip_tta=flip_tta,
            )
    except FileNotFoundError:
        parser.error(f"Image not found: {args.image}")
    except Exception as exc:
        parser.error(str(exc))

    payload = {
        "query": query_label,
        "settings": {
            "model": DEFAULT_MODEL,
            "flip_tta": flip_tta,
            "color_alpha": args.color_alpha,
            "top_k": args.top_k,
        },
        "timings_ms": timings,
        "results": [
            {
                "rank": r.rank,
                "match_pct": round(r.score * 100, 1),
                "visual_pct": round(r.visual_score * 100, 1),
                "color_pct": None if r.color_score is None else round(r.color_score * 100, 1),
                "id": r.id,
                "article_type": r.article_type,
                "base_color": r.base_color,
                "title": r.title,
            }
            for r in results
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print(f"\nQuery : {query_label}")
    print(
        f"Mode  : {DEFAULT_MODEL} | flip TTA={'on' if flip_tta else 'off'} | "
        f"colour alpha={args.color_alpha:.2f} | {timings.get('total_ms', 0):.0f} ms\n"
    )
    print(f"{'#':<3} {'Match':>7} {'Visual':>7} {'Colour':>7}  {'Category':<15} {'Colour':<11} Title")
    print("-" * 100)
    for r in results:
        colour = "   —   " if r.color_score is None else f"{r.color_score * 100:6.1f}%"
        print(
            f"{r.rank:<3} {r.score * 100:6.1f}% {r.visual_score * 100:6.1f}% {colour:>7}  "
            f"{r.article_type[:15]:<15} {r.base_color[:11]:<11} {r.title[:44]}"
        )
    print()


if __name__ == "__main__":
    main()
