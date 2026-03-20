"""
Test suite for MobileSAM API
"""

import os
import base64
import pytest
import requests
import numpy as np
import cv2
from io import BytesIO

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")


class TestHealth:
    """Test health endpoints"""

    def test_health(self):
        response = requests.get(f"{API_BASE_URL}/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data

    def test_ready(self):
        response = requests.get(f"{API_BASE_URL}/ready")
        assert response.status_code == 200

    def test_root(self):
        response = requests.get(f"{API_BASE_URL}/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data


class TestPredict:
    """Test prediction endpoints"""

    @pytest.fixture
    def sample_image(self, tmp_path):
        """Create a sample test image"""
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        cv2.circle(img, (256, 256), 100, (255, 255, 255), -1)
        filepath = tmp_path / "test.png"
        cv2.imwrite(str(filepath), img)
        return filepath

    def test_predict_json(self, sample_image):
        """Test /predict endpoint returns JSON with base64 mask"""
        with open(sample_image, 'rb') as f:
            response = requests.post(
                f"{API_BASE_URL}/predict",
                files={"image": ("test.png", f, "image/png")},
                data={"x": "256", "y": "256", "labels": "1"}
            )

        assert response.status_code == 200
        data = response.json()
        assert "mask_base64" in data
        assert "iou_score" in data
        assert "mask_shape" in data

    def test_predict_mask(self, sample_image):
        """Test /predict/mask endpoint returns PNG file"""
        with open(sample_image, 'rb') as f:
            response = requests.post(
                f"{API_BASE_URL}/predict/mask",
                files={"image": ("test.png", f, "image/png")},
                data={"x": "256", "y": "256", "labels": "1"}
            )

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"

        # Verify it's a valid PNG
        img_array = np.frombuffer(response.content, dtype=np.uint8)
        mask = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
        assert mask is not None

    def test_predict_multiple_points(self, sample_image):
        """Test with multiple point prompts"""
        with open(sample_image, 'rb') as f:
            response = requests.post(
                f"{API_BASE_URL}/predict",
                files={"image": ("test.png", f, "image/png")},
                data={"x": "200,300", "y": "200,300", "labels": "1,1"}
            )

        assert response.status_code == 200

    def test_predict_invalid_image(self):
        """Test with invalid image data"""
        response = requests.post(
            f"{API_BASE_URL}/predict",
            files={"image": ("test.txt", b"not an image", "text/plain")},
            data={"x": "256", "y": "256", "labels": "1"}
        )
        assert response.status_code == 400


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
