"""
API tests using FastAPI TestClient (in-process, no separate server).
Predict tests are skipped if ONNX decoder files are not present under models/.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient

from app.main import app

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _decoder_onnx_exists() -> bool:
    decoder = MODELS_DIR / "mobile_sam_decoder.onnx"
    alt = MODELS_DIR / "mobile_sam_onnx_fp32.onnx"
    return decoder.exists() or alt.exists()


skip_without_model = pytest.mark.skipif(
    not _decoder_onnx_exists(),
    reason="Place mobile_sam_decoder.onnx or mobile_sam_onnx_fp32.onnx in models/",
)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_image(tmp_path):
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(img, (256, 256), 100, (255, 255, 255), -1)
    filepath = tmp_path / "test.png"
    cv2.imwrite(str(filepath), img)
    return filepath


class TestHealth:
    """Test health endpoints"""

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data

    def test_ready(self, client):
        response = client.get("/ready")
        assert response.status_code == 200

    def test_root(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data


class TestPredict:
    """Test prediction endpoints"""

    @skip_without_model
    def test_predict_json(self, client, sample_image):
        with open(sample_image, "rb") as f:
            response = client.post(
                "/predict",
                files={"image": ("test.png", f, "image/png")},
                data={"x": "256", "y": "256", "labels": "1"},
            )

        assert response.status_code == 200
        data = response.json()
        assert "mask_base64" in data
        assert "iou_score" in data
        assert "mask_shape" in data

    @skip_without_model
    def test_predict_mask(self, client, sample_image):
        with open(sample_image, "rb") as f:
            response = client.post(
                "/predict/mask",
                files={"image": ("test.png", f, "image/png")},
                data={"x": "256", "y": "256", "labels": "1"},
            )

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"

        img_array = np.frombuffer(response.content, dtype=np.uint8)
        mask = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
        assert mask is not None

    @skip_without_model
    def test_predict_non_center_point(self, client, sample_image):
        """Single point off-center (current ONNX export uses one prompt point)."""
        with open(sample_image, "rb") as f:
            response = client.post(
                "/predict",
                files={"image": ("test.png", f, "image/png")},
                data={"x": "200", "y": "300", "labels": "1"},
            )

        assert response.status_code == 200

    def test_predict_invalid_image(self, client):
        response = client.post(
            "/predict",
            files={"image": ("test.txt", b"not an image", "text/plain")},
            data={"x": "256", "y": "256", "labels": "1"},
        )
        if _decoder_onnx_exists():
            assert response.status_code == 400
        else:
            assert response.status_code == 503


@pytest.mark.skipif(
    os.environ.get("MOBILESAM_LIVE_API") != "1",
    reason="Set MOBILESAM_LIVE_API=1 and start the server to run live HTTP tests",
)
class TestLiveServer:
    """Optional: same checks against a running uvicorn (MOBILESAM_LIVE_API=1)."""

    def test_health_live(self):
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
