"""Tantu web app: FastAPI backend serving the search UI and JSON API.

Run:
    uvicorn app:app --host 127.0.0.1 --port 8000

The embedding model is loaded once at start-up and kept in memory. Uploaded images
are decoded in memory and never written to disk.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from tantu.config import (
    BENCHMARK_PATH,
    CATALOG_PATH,
    DATA_DIR,
    DEFAULT_CANDIDATES,
    DEFAULT_COLOR_ALPHA,
    DEFAULT_FLIP_TTA,
    DEFAULT_MODEL,
    DEFAULT_TOP_K,
    IMAGE_DIR,
    MODELS,
    ROOT,
)
from tantu.embeddings import load_rgb_image
from tantu.search import SearchEngine

WEB_DIR = ROOT / "web"
SAMPLES_PATH = DATA_DIR / "samples.json"

MAX_UPLOAD_BYTES = 12 * 1024 * 1024  # 12 MB
MAX_IMAGE_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

app = FastAPI(
    title="Tantu - Textile Visual Search",
    description="LabhTex AI/ML assignment: image similarity search with FashionSigLIP + FAISS.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")

# Loaded once at import time so the first search request does not pay model-load latency.
engine = SearchEngine(DEFAULT_MODEL)
_ = engine.embedder


def _read_json(path: Path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def _sample_rows() -> list[dict]:
    catalog = engine.catalog.set_index("id")
    rows = []
    for sample in _read_json(SAMPLES_PATH, []):
        product_id = int(sample["id"])
        if product_id not in catalog.index:
            continue
        row = catalog.loc[product_id]
        rows.append(
            {
                "id": product_id,
                "label": sample["label"],
                "tag": sample["tag"],
                "title": str(row["title"]),
                "article_type": str(row["article_type"]),
                "base_color": str(row["base_color"]),
                "gender": str(row["gender"]),
                "image_url": f"/images/{row['filename']}",
            }
        )
    return rows


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "indexed": engine.size,
        "categories": int(engine.catalog["article_type"].nunique()),
        "model": MODELS[engine.model_key]["label"],
        "color_rerank_available": engine.color_features is not None,
        "defaults": {
            "flip_tta": DEFAULT_FLIP_TTA,
            "color_alpha_pct": int(round(DEFAULT_COLOR_ALPHA * 100)),
            "top_k": DEFAULT_TOP_K,
        },
    }


@app.get("/api/samples")
def samples() -> dict:
    return {"samples": _sample_rows()}


@app.get("/api/benchmark")
def benchmark() -> dict:
    report = _read_json(BENCHMARK_PATH, None)
    if report is None:
        raise HTTPException(status_code=404, detail="Benchmark report not found. Run scripts/benchmark.py.")
    return report


@app.post("/api/search")
async def search(
    file: Annotated[UploadFile | None, File()] = None,
    sample_id: Annotated[int | None, Form()] = None,
    top_k: Annotated[int, Form(ge=1, le=10)] = DEFAULT_TOP_K,
    flip_tta: Annotated[bool, Form()] = DEFAULT_FLIP_TTA,
    color_alpha: Annotated[float, Form(ge=0.0, le=0.5)] = DEFAULT_COLOR_ALPHA,
) -> dict:
    if (file is None) == (sample_id is None):
        raise HTTPException(
            status_code=400,
            detail="Send exactly one query: an image file or a sample_id.",
        )

    query_meta: dict
    exclude_ids: list[int] = []
    started = time.perf_counter()

    if sample_id is not None:
        sample = next((row for row in _sample_rows() if row["id"] == sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail="Unknown sample_id.")
        try:
            image = load_rgb_image(IMAGE_DIR / f"{sample_id}.jpg")
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Sample image could not be read.") from exc
        exclude_ids = [sample_id]
        query_meta = {
            "source": "sample",
            "id": sample_id,
            "label": sample["label"],
            "title": sample["title"],
            "article_type": sample["article_type"],
            "base_color": sample["base_color"],
            "gender": sample["gender"],
            "image_url": sample["image_url"],
        }
    else:
        assert file is not None
        payload = await file.read(MAX_UPLOAD_BYTES + 1)
        if not payload:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image is larger than 12 MB.")
        try:
            with Image.open(io.BytesIO(payload)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(payload)) as raw:
                image = load_rgb_image(raw)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Could not read that image. Please upload a JPG, PNG or WebP file.",
            ) from exc
        display_name = (file.filename or "Uploaded image").strip()[:80] or "Uploaded image"
        query_meta = {
            "source": "upload",
            "label": display_name,
            "title": display_name,
            "article_type": None,
            "base_color": None,
            "gender": None,
            "image_url": None,
        }

    try:
        results, timings = engine.search_image(
            image,
            top_k=top_k,
            candidates=DEFAULT_CANDIDATES,
            color_alpha=color_alpha,
            flip_tta=flip_tta,
            exclude_ids=exclude_ids,
        )
    except Exception as exc:  # pragma: no cover - defensive API boundary
        raise HTTPException(status_code=500, detail="Search failed while encoding the image.") from exc

    total_ms = round((time.perf_counter() - started) * 1000.0, 1)
    formatted = []
    for result in results:
        formatted.append(
            {
                "rank": result.rank,
                "id": result.id,
                "title": result.title,
                "article_type": result.article_type,
                "master_category": result.master_category,
                "base_color": result.base_color,
                "gender": result.gender,
                "image_url": f"/images/{result.filename}",
                "score_pct": round(result.score * 100.0, 1),
                "visual_pct": round(result.visual_score * 100.0, 1),
                "color_pct": None if result.color_score is None else round(result.color_score * 100.0, 1),
            }
        )

    return {
        "query": query_meta,
        "results": formatted,
        "meta": {
            "model_key": engine.model_key,
            "model_label": MODELS[engine.model_key]["label"],
            "catalog_size": engine.size,
            "top_k": top_k,
            "candidates": DEFAULT_CANDIDATES if color_alpha > 0 else top_k,
            "flip_tta": flip_tta,
            "color_alpha": color_alpha,
            "excluded_self": bool(exclude_ids),
            "encode_ms": timings.get("encode_ms"),
            "search_ms": timings.get("search_ms"),
            "api_ms": total_ms,
            "score_definition": (
                "Positive cosine similarity x 100. Final score blends visual and colour "
                "similarity when colour re-ranking is on."
            ),
        },
    }
