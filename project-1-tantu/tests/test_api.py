import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import app as app_module


@pytest.fixture(scope="module")
def client():
    return TestClient(app_module.app)


def _query_image_bytes() -> bytes:
    image = Image.new("RGB", (360, 480), (247, 245, 240))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((70, 60, 290, 420), radius=30, fill=(38, 86, 150))
    draw.rectangle((120, 130, 240, 240), fill=(238, 190, 60))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def test_health_and_samples(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["indexed"] == 1000
    assert body["categories"] == 29
    assert body["color_rerank_available"] is True
    assert set(body["defaults"]) == {"flip_tta", "color_alpha_pct", "top_k"}

    samples = client.get("/api/samples")
    assert samples.status_code == 200
    rows = samples.json()["samples"]
    assert len(rows) == 6
    assert all(row["image_url"].startswith("/images/") for row in rows)


def test_sample_search_returns_top_five_and_excludes_self(client):
    response = client.post(
        "/api/search",
        data={"sample_id": "52883", "top_k": "5", "flip_tta": "true", "color_alpha": "0.15"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["query"]["source"] == "sample"
    assert body["query"]["image_url"] == "/images/52883.jpg"
    assert len(body["results"]) == 5
    assert all(row["id"] != 52883 for row in body["results"])
    scores = [row["score_pct"] for row in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert body["meta"]["excluded_self"] is True
    assert body["meta"]["flip_tta"] is True
    assert body["meta"]["color_alpha"] == 0.15
    assert body["meta"]["candidates"] == 50
    assert all(row["color_pct"] is not None for row in body["results"])


def test_upload_search_visual_only(client):
    response = client.post(
        "/api/search",
        data={"top_k": "5", "flip_tta": "false", "color_alpha": "0"},
        files={"file": ("blue-swatch.jpg", _query_image_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["query"]["source"] == "upload"
    assert body["query"]["label"] == "blue-swatch.jpg"
    assert len(body["results"]) == 5
    assert body["meta"]["excluded_self"] is False
    assert body["meta"]["flip_tta"] is False
    assert body["meta"]["color_alpha"] == 0.0
    assert all(row["color_pct"] is None for row in body["results"])
    assert all(0 <= row["score_pct"] <= 100 for row in body["results"])


def test_rejects_invalid_requests(client):
    neither = client.post("/api/search", data={"top_k": "5"})
    assert neither.status_code == 400

    both = client.post(
        "/api/search",
        data={"sample_id": "52883"},
        files={"file": ("x.jpg", _query_image_bytes(), "image/jpeg")},
    )
    assert both.status_code == 400

    unknown = client.post("/api/search", data={"sample_id": "999999"})
    assert unknown.status_code == 404

    bad_file = client.post(
        "/api/search",
        files={"file": ("notes.txt", b"this is not an image", "text/plain")},
    )
    assert bad_file.status_code == 400

    too_many = client.post(
        "/api/search", data={"sample_id": "52883", "top_k": "99"}
    )
    assert too_many.status_code == 422
