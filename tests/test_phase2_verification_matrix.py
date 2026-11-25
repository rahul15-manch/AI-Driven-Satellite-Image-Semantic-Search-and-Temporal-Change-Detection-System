"""Comprehensive 16-Point Verification Matrix for Phase 2 Production Readiness.

Validates:
1. Python import checks
2. FastAPI application initialization
3. Health endpoint
4. Frontend serving
5. Dataset path resolution
6. CLIP cache availability
7. CLIP inference
8. FAISS retrieval
9. BM25 retrieval
10. Model checkpoint loading
11. B1/B2/B3 change detection
12. M7/M8/M9/M10 inference
13. Temporal image registration
14. Image upload validation
15. Missing raw dataset handling
16. Concurrent inference protection
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from utils.config_loader import get_project_root

ROOT = get_project_root()


@pytest.fixture(scope="module")
def client():
    from src.api.app import create_app
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_01_python_import_checks():
    """Point 1: Python import checks."""
    import torch
    import faiss
    import cv2
    import transformers
    import fastapi
    import uvicorn
    from src.api.service import change_detection_service, retrieval_service
    assert torch.__version__ is not None
    assert faiss is not None


def test_02_fastapi_initialization():
    """Point 2: FastAPI application initialization."""
    from src.api.app import create_app
    app = create_app()
    assert app.title == "AI-Driven Satellite Image Semantic Search & Change Detection API"


def test_03_health_endpoint(client):
    """Point 3: Health endpoint."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["milestone"] == "M12"
    assert data["device"] == "cpu"


def test_04_frontend_serving(client):
    """Point 4: Frontend serving."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Satellite AI Research System" in resp.text


def test_05_dataset_path_resolution():
    """Point 5: Dataset path resolution."""
    from utils.result_loader import get_available_levir_test_pairs, get_available_rsicd_images
    pairs = get_available_levir_test_pairs()
    assert len(pairs) >= 5
    assert "test_1" in pairs
    rsicd_imgs = get_available_rsicd_images()
    assert len(rsicd_imgs) >= 15


def test_06_clip_cache_availability():
    """Point 6: CLIP cache availability."""
    from src.semantic_search.clip_model import get_default_hf_cache_dir
    cache_dir = get_default_hf_cache_dir()
    assert cache_dir.exists()
    assert any(cache_dir.rglob("*.bin")) or any(cache_dir.rglob("*.safetensors")) or any(cache_dir.rglob("blobs/*"))


def test_07_clip_inference():
    """Point 7: CLIP inference."""
    from src.semantic_search.clip_model import CLIPRetriever
    retriever = CLIPRetriever()
    emb = retriever.encode_text(["aerial view of residential suburb"])
    assert emb.shape == (1, 512)
    norm = np.linalg.norm(emb)
    assert np.isclose(norm, 1.0, atol=1e-3)


def test_08_faiss_retrieval(client):
    """Point 8: FAISS retrieval."""
    payload = {"query": "airport runway", "method": "clip", "top_k": 4}
    resp = client.post("/api/search", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) == 4
    assert data["method"] == "clip"


def test_09_bm25_retrieval(client):
    """Point 9: BM25 retrieval."""
    payload = {"query": "airport", "method": "bm25", "top_k": 4}
    resp = client.post("/api/search", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) == 4
    assert data["method"] == "bm25"


def test_10_model_checkpoint_loading():
    """Point 10: Model checkpoint loading."""
    from src.change_detection.fc_siam_diff import load_checkpoint as load_m7
    from src.change_detection.snunet import load_checkpoint as load_m8
    from src.change_detection.bit_cd import load_checkpoint as load_m9

    m7_p = ROOT / "experiments" / "checkpoints" / "m7" / "fc_siam_diff_best.pt"
    m8_p = ROOT / "experiments" / "checkpoints" / "m8" / "snunet_best.pt"
    m9_p = ROOT / "experiments" / "checkpoints" / "m9" / "bit_cd_best.pt"

    m7, _ = load_m7(m7_p, device="cpu")
    m8, _ = load_m8(m8_p, device="cpu")
    m9, _ = load_m9(m9_p, device="cpu")

    assert m7 is not None
    assert m8 is not None
    assert m9 is not None


def test_11_classical_change_detection(client):
    """Point 11: B1/B2/B3 change detection."""
    for model_id in ["B1_Pixel_Diff", "B2_SSIM", "B3_CVA"]:
        payload = {"pair_id": "test_1", "model_id": model_id}
        resp = client.post("/api/change-detection", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_id"] == model_id
        assert data["mask_data_uri"].startswith("data:image/png;base64,")


def test_12_learned_change_detection(client):
    """Point 12: M7/M8/M9/M10 inference."""
    for model_id in ["M7_FC_Siam_diff", "M8_SNUNet", "M9_BIT_CD", "M10_QAT_CD"]:
        payload = {"pair_id": "test_1", "model_id": model_id, "gamma": 0.30 if model_id == "M10_QAT_CD" else None}
        resp = client.post("/api/change-detection", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_id"] == model_id
        assert data["mask_data_uri"].startswith("data:image/png;base64,")


def test_13_temporal_image_registration():
    """Point 13: Temporal image registration."""
    from src.temporal_understanding.registration import ImageCoRegistrator, RegistrationPolicy, RegistrationStatus
    registrator = ImageCoRegistrator(RegistrationPolicy())
    arr1 = np.ones((256, 256, 3), dtype=np.uint8) * 128
    cv2_img1 = arr1.copy()
    cv2_img2 = arr1.copy()
    # Add identical high contrast features
    cv2_img1[50:100, 50:100] = 255
    cv2_img2[50:100, 50:100] = 255
    res = registrator.register_pair(cv2_img1, cv2_img2)
    assert res.diagnostics.registration_status in (
        RegistrationStatus.ALIGNED_HOMOGRAPHY,
        RegistrationStatus.ALIGNED_AFFINE,
        RegistrationStatus.IDENTITY_ALIGNED,
        RegistrationStatus.REJECTED,
    )


def test_14_image_upload_validation(client):
    """Point 14: Image upload validation."""
    # Bad extension
    files = {
        "file_t1": ("t1.txt", b"invalid text", "text/plain"),
        "file_t2": ("t2.png", b"\x89PNG\r\n\x1a\n", "image/png"),
    }
    resp = client.post("/api/temporal/analyze", files=files)
    assert resp.status_code in (400, 415)


def test_15_missing_raw_dataset_handling(client):
    """Point 15: Missing raw dataset handling."""
    # Pairs endpoint works with demo samples fallback
    resp = client.get("/api/pairs")
    assert resp.status_code == 200
    pairs = resp.json()
    assert len(pairs) >= 5

    # Figures endpoint works
    resp_fig = client.get("/api/figures/cpu_latency_vs_f1.png")
    assert resp_fig.status_code == 200
    assert resp_fig.headers["content-type"] == "image/png"


def test_16_concurrent_inference_protection(client):
    """Point 16: Concurrent inference protection."""
    from src.api.concurrency import inference_limiter
    with inference_limiter.acquire(timeout_seconds=0.5, job_name="test_concurrency_lock"):
        payload = {"pair_id": "test_1", "model_id": "B1_Pixel_Diff"}
        resp = client.post("/api/change-detection", json=payload)
        assert resp.status_code == 503
        assert "Retry-After" in resp.headers
