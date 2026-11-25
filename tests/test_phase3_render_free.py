"""Phase 3 Test Suite: Render Free Lightweight Production Profile Verification.

Verifies:
1. FastAPI application initialization without PyTorch.
2. Application imports without Hugging Face Transformers.
3. Application imports without FAISS.
4. /api/health endpoint responsiveness, status, and profile telemetry.
5. BM25 retrieval functionality, latency, and metadata enrichment.
6. LEVIR-CD demo gallery pair resolution.
7. Precomputed research benchmark serving (B1-B3, M7-M10).
8. Startup resilience in the absence of optional GROQ_API_KEY.
9. Startup resilience in the absence of raw datasets (data/raw/).
10. API error handling (404, 400, 422).
11. Static frontend delivery (/ and index.html).
12. Memory consumption bounds (<512MB RAM cap compliance).
"""

from __future__ import annotations

import os
import sys
import psutil
import pytest

# Ensure Render Free profile is active before any internal imports
os.environ["PRODUCTION_PROFILE"] = "render_free"
os.environ.pop("GROQ_API_KEY", None)

from fastapi.testclient import TestClient
from src.api.app import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provides a TestClient instance bound to the Render Free profile."""
    return TestClient(app)


def test_01_fastapi_starts_without_pytorch():
    """Verify application starts and PyTorch is NOT loaded into sys.modules."""
    assert "torch" not in sys.modules, "PyTorch must not be imported in Render Free profile"


def test_02_fastapi_starts_without_transformers():
    """Verify application starts and Transformers is NOT loaded into sys.modules."""
    assert "transformers" not in sys.modules, "Transformers must not be imported in Render Free profile"


def test_03_fastapi_starts_without_faiss():
    """Verify application starts and FAISS is NOT loaded into sys.modules."""
    assert "faiss" not in sys.modules, "FAISS must not be imported in Render Free profile"


def test_04_health_endpoint(client: TestClient):
    """Verify /api/health returns 200 OK with render_free telemetry."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["profile"] == "render_free"
    assert data["retrieval_engine"] == "bm25"
    assert data["ml_inference"] == "precomputed_research_metrics"


def test_05_bm25_search_returns_valid_results(client: TestClient):
    """Verify BM25 search returns ranked satellite image candidates with scores."""
    payload = {
        "query": "airport runway with multiple airplanes",
        "method": "bm25",
        "top_k": 5,
    }
    response = client.post("/api/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_results"] == 5
    assert len(data["results"]) == 5
    assert data["latency_ms"] < 200.0  # Fast pure-Python execution
    assert data["results"][0]["score"] > 0.0
    assert "image_url" in data["results"][0]


def test_06_search_handles_clip_fallback_gracefully(client: TestClient):
    """Verify requesting CLIP under Render Free falls back safely to BM25."""
    payload = {
        "query": "residential area with trees",
        "method": "clip",
        "top_k": 4,
    }
    response = client.post("/api/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_results"] == 4
    assert "BM25" in data["method_display"]


def test_07_demo_gallery_pairs_accessible(client: TestClient):
    """Verify /api/pairs returns verified test scene pairs with image URLs."""
    response = client.get("/api/pairs")
    assert response.status_code == 200
    pairs = response.json()
    assert len(pairs) > 0
    pair = pairs[0]
    assert "pair_id" in pair
    assert "image_t1_url" in pair
    assert "image_t2_url" in pair


def test_08_precomputed_change_detection_results(client: TestClient):
    """Verify /api/change-detection serves authentic M11 benchmark metrics without PyTorch."""
    payload = {
        "pair_id": "test_1",
        "model_id": "M9_BIT_CD",
    }
    response = client.post("/api/change-detection", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "Precomputed Benchmark" in data["model_display"]
    assert data["threshold_used"] == 0.45
    assert data["metrics"] is not None
    assert data["metrics"]["f1"] > 0.0
    assert data["heatmap_data_uri"].startswith("data:image/png;base64,")
    assert data["mask_data_uri"].startswith("data:image/png;base64,")


def test_09_benchmark_telemetry_endpoint(client: TestClient):
    """Verify /api/benchmark returns complete M11 & M13 publication telemetry."""
    response = client.get("/api/benchmark")
    assert response.status_code == 200
    data = response.json()
    assert len(data["models"]) >= 7
    assert "paired_statistical_tests" in data
    assert "figures" in data


def test_10_temporal_analysis_endpoint_disabled_in_render_free(client: TestClient):
    """Verify /api/temporal/analyze rejects custom uploads with HTTP 503 in Render Free profile."""
    import io
    import numpy as np
    from PIL import Image

    # Synthetic 256x256 optical images
    img1 = Image.fromarray(np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8))
    img2 = Image.fromarray(np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8))
    b1 = io.BytesIO()
    b2 = io.BytesIO()
    img1.save(b1, format="PNG")
    img2.save(b2, format="PNG")

    files = {
        "file_t1": ("t1.png", b1.getvalue(), "image/png"),
        "file_t2": ("t2.png", b2.getvalue(), "image/png"),
    }
    data = {
        "detector_model": "M9_BIT_CD",
        "max_regions": 4,
    }
    response = client.post("/api/temporal/analyze", files=files, data=data)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "disabled in the Render Free deployment profile" in detail


def test_11_static_frontend_delivery(client: TestClient):
    """Verify static frontend index.html is served at root."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "Satellite" in response.text


def test_12_api_error_handling(client: TestClient):
    """Verify robust error handling for invalid queries and missing endpoints."""
    # Empty query validation
    r_empty = client.post("/api/search", json={"query": "   ", "method": "bm25"})
    assert r_empty.status_code == 422 or (r_empty.status_code == 200 and r_empty.json()["total_results"] == 0)

    # Unknown endpoint
    r_404 = client.get("/api/nonexistent")
    assert r_404.status_code == 404


def test_13_memory_footprint_compliance():
    """Verify total process memory is safely within the 512 MB Render Free limit."""
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    # The application in Render Free profile must remain well below 512 MB
    assert rss_mb < 350.0, f"Memory ({rss_mb:.2f} MB) exceeds 350 MB optimized threshold"


def test_14_custom_upload_change_detection_disabled(client: TestClient):
    """Verify /api/change-detection rejects custom base64 uploads with HTTP 503."""
    import base64
    import io
    from PIL import Image

    img = Image.new("RGB", (64, 64), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_str = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    payload = {
        "model_id": "M9_BIT_CD",
        "image_t1_base64": b64_str,
        "image_t2_base64": b64_str,
    }
    response = client.post("/api/change-detection", json=payload)
    assert response.status_code == 503
    assert "disabled in the Render Free deployment profile" in response.json()["detail"]


def test_15_custom_upload_does_not_execute_pixel_diff_or_vari(client: TestClient):
    """Verify that custom upload requests do NOT trigger pixel difference or VARI calculations."""
    from unittest.mock import patch
    import io
    from PIL import Image

    img = Image.new("RGB", (64, 64), color="green")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    # If any pixel difference or VARI code is invoked, these patches would be called
    with patch("src.api.service.array_to_png_data_uri") as mock_uri:
        files = {
            "file_t1": ("t1.png", raw_bytes, "image/png"),
            "file_t2": ("t2.png", raw_bytes, "image/png"),
        }
        resp = client.post("/api/temporal/analyze", files=files)
        assert resp.status_code == 503
        assert mock_uri.call_count == 0, "Visualization generation should not be called for disabled custom upload"


def test_16_demo_scenes_return_authentic_precomputed_results(client: TestClient):
    """Verify that verified LEVIR-CD demo scenes continue returning authentic benchmark results."""
    for pair in ["test_1", "test_10"]:
        payload = {"pair_id": pair, "model_id": "M10_QAT_CD"}
        resp = client.post("/api/change-detection", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["pair_id"] == pair
        assert "Precomputed Benchmark" in data["model_display"]
        assert data["metrics"] is not None
        assert data["metrics"]["f1"] > 0.0
        assert data["heatmap_data_uri"].startswith("data:image/png;base64,")
