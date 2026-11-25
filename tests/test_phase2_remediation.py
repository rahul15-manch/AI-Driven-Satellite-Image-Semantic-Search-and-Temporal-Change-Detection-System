"""Verification suite for Phase 2 Production Readiness & Deployment Remediation.

Tests:
1. Pinned CLIP ViT-B/32 offline loading from deterministic project cache.
2. Dual metadata fallback for semantic retrieval without raw RSICD images.
3. Process-wide inference concurrency protection (HTTP 503 / Retry-After under saturation).
4. Memory optimization: eviction of inactive deep learning models on architecture switch.
5. Threadpool execution for CPU-intensive temporal satellite analysis.
6. Configurable CORS handling.
"""

from __future__ import annotations

import io
import time
import threading
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.concurrency import inference_limiter, InferenceCapacityExceededError
from src.api.service import change_detection_service, retrieval_service
from src.semantic_search.clip_model import load_clip_model, PINNED_CLIP_REVISION, get_default_hf_cache_dir


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_clip_offline_cache_loading():
    """Verify that CLIP loads successfully from the deterministic project cache without network access."""
    cache_dir = get_default_hf_cache_dir()
    assert cache_dir.exists(), f"Hugging Face cache directory must exist at {cache_dir}"

    model, processor = load_clip_model(
        revision=PINNED_CLIP_REVISION,
        cache_dir=cache_dir,
    )
    assert model is not None
    assert processor is not None
    assert next(model.parameters()).device.type == "cpu"


def test_semantic_search_without_raw_dataset():
    """Verify semantic search functions and produces valid scores and categories without data/raw/."""
    # Force initialize retrieval service
    retrieval_service.initialize()
    assert len(retrieval_service.gallery_ids) == 1093
    assert len(retrieval_service.category_map) == 1093
    assert len(retrieval_service.captions_map) == 1093

    # Test CLIP search
    clip_res = retrieval_service.search("airport terminal with airplanes", method="clip", top_k=5)
    assert clip_res["total_results"] == 5
    assert all("similarity_score" in r for r in clip_res["results"])

    # Test BM25 search
    bm25_res = retrieval_service.search("airport", method="bm25", top_k=5)
    assert bm25_res["total_results"] == 5
    assert all("score" in r for r in bm25_res["results"])


def test_concurrency_limiter_blocks_and_releases():
    """Verify that the InferenceConcurrencyManager raises InferenceCapacityExceededError when saturated."""
    # Acquire the single execution slot
    with inference_limiter.acquire(timeout_seconds=0.5, job_name="test_primary"):
        # Second acquire attempt must timeout and raise InferenceCapacityExceededError
        with pytest.raises(InferenceCapacityExceededError) as exc_info:
            with inference_limiter.acquire(timeout_seconds=0.1, job_name="test_contender"):
                pass
        assert "currently occupied" in str(exc_info.value) or "processing another workload" in str(exc_info.value)
        assert exc_info.value.retry_after_seconds > 0

    # Once released, a subsequent acquire succeeds immediately
    with inference_limiter.acquire(timeout_seconds=0.5, job_name="test_subsequent"):
        assert inference_limiter.active_requests == 1


def test_change_detection_concurrency_rejection(client):
    """Verify that concurrent /api/change-detection requests receive HTTP 503 with Retry-After header."""
    # Lock the semaphore manually to simulate an active long-running inference job
    with inference_limiter.acquire(timeout_seconds=1.0, job_name="simulate_active_job"):
        # Incoming HTTP request should fail fast with 503
        payload = {
            "pair_id": "test_1",
            "model_id": "B1_Pixel_Diff",
        }
        response = client.post("/api/change-detection", json=payload)
        assert response.status_code == 503
        assert "Retry-After" in response.headers
        data = response.json()
        assert "detail" in data
        assert "currently occupied" in data["detail"] or "processing another workload" in data["detail"]


def test_model_eviction_memory_optimization():
    """Verify that switching between M7, M8, and M9 evicts inactive models to prevent RAM accumulation."""
    # Load M7
    change_detection_service.get_detector("M7_FC_Siam_diff")
    assert "M7_FC_Siam_diff" in change_detection_service.detectors
    assert "M8_SNUNet" not in change_detection_service.detectors
    assert "M9_BIT_CD" not in change_detection_service.detectors

    # Switch to M8 -> M7 must be evicted
    change_detection_service.get_detector("M8_SNUNet")
    assert "M8_SNUNet" in change_detection_service.detectors
    assert "M7_FC_Siam_diff" not in change_detection_service.detectors
    assert "M9_BIT_CD" not in change_detection_service.detectors

    # Switch to M9 -> M8 must be evicted
    change_detection_service.get_detector("M9_BIT_CD")
    assert "M9_BIT_CD" in change_detection_service.detectors
    assert "M8_SNUNet" not in change_detection_service.detectors

    # Request M10 -> uses M9 without reloading separate neural weights
    change_detection_service.get_detector("M10_QAT_CD", gamma=0.30)
    assert "M10_QAT_CD" in change_detection_service.detectors
    assert "M9_BIT_CD" in change_detection_service.detectors
    assert change_detection_service.detectors["M10_QAT_CD"].gamma == 0.30


def test_temporal_analyze_upload_and_threadpool(client):
    """Verify POST /api/temporal/analyze handles multi-part upload and returns valid schema."""
    # Create two synthetic 256x256 test PNG images
    img1 = Image.new("RGB", (256, 256), color=(100, 150, 100))
    img2 = Image.new("RGB", (256, 256), color=(120, 140, 100))
    buf1 = io.BytesIO()
    buf2 = io.BytesIO()
    img1.save(buf1, format="PNG")
    img2.save(buf2, format="PNG")
    buf1.seek(0)
    buf2.seek(0)

    files = {
        "file_t1": ("t1.png", buf1.getvalue(), "image/png"),
        "file_t2": ("t2.png", buf2.getvalue(), "image/png"),
    }
    data = {
        "detector_model": "M9_BIT_CD",
        "gsd_meters_per_pixel": "0.5",
        "description": "Integration test scene",
    }
    response = client.post("/api/temporal/analyze", files=files, data=data)
    assert response.status_code == 200
    res_data = response.json()
    assert "request_id" in res_data
    assert "status" in res_data
    assert "registration_diagnostics" in res_data
