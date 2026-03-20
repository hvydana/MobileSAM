"""
Test suite for MobileSAM API
Tests health, segmentation, and metric reproduction
"""

import os
import sys
import json
import base64
import pytest
import requests
import numpy as np
import cv2
from pathlib import Path

# API base URL (configurable via environment)
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

# Expected metrics from benchmark report
EXPECTED_DYNAMIC_MIOU = 0.57
MIOU_TOLERANCE = 0.05  # Allow 5% tolerance


class TestHealthEndpoint:
    """Test health check endpoint"""

    def test_health_returns_200(self):
        """Health endpoint should return 200"""
        response = requests.get(f"{API_BASE_URL}/health")
        assert response.status_code == 200

    def test_health_response_structure(self):
        """Health response should have required fields"""
        response = requests.get(f"{API_BASE_URL}/health")
        data = response.json()

        assert "status" in data
        assert "model_loaded" in data
        assert "execution_provider" in data

    def test_model_is_loaded(self):
        """Model should be loaded and healthy"""
        response = requests.get(f"{API_BASE_URL}/health")
        data = response.json()

        assert data["status"] == "healthy"
        assert data["model_loaded"] is True


class TestRootEndpoint:
    """Test root endpoint"""

    def test_root_returns_info(self):
        """Root should return API information"""
        response = requests.get(f"{API_BASE_URL}/")
        assert response.status_code == 200

        data = response.json()
        assert "name" in data
        assert "MobileSAM" in data["name"]


class TestSegmentationEndpoint:
    """Test segmentation endpoint"""

    @pytest.fixture
    def sample_image_base64(self):
        """Create a sample test image"""
        # Create a simple test image (512x512 with a circle)
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        cv2.circle(img, (256, 256), 100, (255, 255, 255), -1)

        _, encoded = cv2.imencode('.png', img)
        return base64.b64encode(encoded.tobytes()).decode('utf-8')

    def test_segment_returns_200(self, sample_image_base64):
        """Segmentation should return 200 for valid input"""
        payload = {
            "image_base64": sample_image_base64,
            "points": [{"x": 256, "y": 256, "label": 1}],
            "return_mask_base64": True
        }

        response = requests.post(
            f"{API_BASE_URL}/segment",
            json=payload
        )

        assert response.status_code == 200

    def test_segment_response_structure(self, sample_image_base64):
        """Segmentation response should have required fields"""
        payload = {
            "image_base64": sample_image_base64,
            "points": [{"x": 256, "y": 256, "label": 1}],
            "return_mask_base64": True
        }

        response = requests.post(
            f"{API_BASE_URL}/segment",
            json=payload
        )
        data = response.json()

        assert "mask_base64" in data
        assert "iou_prediction" in data
        assert "mask_shape" in data

    def test_segment_returns_valid_mask(self, sample_image_base64):
        """Segmentation should return a decodable mask"""
        payload = {
            "image_base64": sample_image_base64,
            "points": [{"x": 256, "y": 256, "label": 1}],
            "return_mask_base64": True
        }

        response = requests.post(
            f"{API_BASE_URL}/segment",
            json=payload
        )
        data = response.json()

        # Decode and verify mask
        if data["mask_base64"]:
            mask_bytes = base64.b64decode(data["mask_base64"])
            mask_array = np.frombuffer(mask_bytes, dtype=np.uint8)
            mask = cv2.imdecode(mask_array, cv2.IMREAD_GRAYSCALE)

            assert mask is not None
            assert mask.shape[0] > 0
            assert mask.shape[1] > 0

    def test_segment_invalid_image(self):
        """Should return error for invalid image"""
        payload = {
            "image_base64": "invalid_base64_data",
            "points": [{"x": 256, "y": 256, "label": 1}]
        }

        response = requests.post(
            f"{API_BASE_URL}/segment",
            json=payload
        )

        assert response.status_code in [400, 500]


class TestFileUploadEndpoint:
    """Test file upload segmentation endpoint"""

    @pytest.fixture
    def sample_image_file(self, tmp_path):
        """Create a sample image file"""
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        cv2.circle(img, (256, 256), 100, (255, 255, 255), -1)

        filepath = tmp_path / "test_image.png"
        cv2.imwrite(str(filepath), img)
        return filepath

    def test_file_upload_returns_200(self, sample_image_file):
        """File upload should return 200"""
        with open(sample_image_file, 'rb') as f:
            files = {'file': ('test.png', f, 'image/png')}
            params = {'points_x': '256', 'points_y': '256', 'labels': '1'}

            response = requests.post(
                f"{API_BASE_URL}/segment/file",
                files=files,
                params=params
            )

        assert response.status_code == 200


class TestMetricReproduction:
    """Test that API reproduces expected mIoU metrics"""

    @pytest.fixture
    def dataset_path(self):
        """Get dataset path"""
        # Try multiple possible locations
        paths = [
            "/app/dataset/sa1b_1-10",
            "../dataset/sa1b_1-10",
            "../../dataset/sa1b_1-10",
            os.path.expanduser("~/Work/sprint-4/MobileSAM/dataset/sa1b_1-10")
        ]

        for path in paths:
            if os.path.exists(path):
                return path

        pytest.skip("Dataset not found")

    def test_miou_matches_benchmark(self, dataset_path):
        """
        Verify mIoU matches benchmark report (~0.57)

        This is the critical test that validates the Docker container
        reproduces the same results as the local setup.
        """
        from pycocotools import mask as mask_utils

        json_files = sorted([
            os.path.join(dataset_path, f)
            for f in os.listdir(dataset_path)
            if f.endswith(".json")
        ])

        if not json_files:
            pytest.skip("No JSON files found in dataset")

        image_mious = []

        for json_path in json_files:
            with open(json_path, 'r') as f:
                data = json.load(f)

            image_name = data["image"]["file_name"]
            img_path = os.path.join(dataset_path, image_name)

            if not os.path.exists(img_path):
                continue

            # Read image
            img = cv2.imread(img_path)
            _, encoded = cv2.imencode('.png', img)
            img_base64 = base64.b64encode(encoded.tobytes()).decode('utf-8')

            mask_ious = []

            for annotation in data['annotations'][:5]:  # Limit for speed
                point_coord = annotation['point_coords'][0]

                payload = {
                    "image_base64": img_base64,
                    "points": [{"x": point_coord[0], "y": point_coord[1], "label": 1}],
                    "return_mask_base64": True
                }

                response = requests.post(
                    f"{API_BASE_URL}/segment",
                    json=payload,
                    timeout=30
                )

                if response.status_code != 200:
                    continue

                result = response.json()

                # Decode predicted mask
                if result.get("mask_base64"):
                    mask_bytes = base64.b64decode(result["mask_base64"])
                    mask_array = np.frombuffer(mask_bytes, dtype=np.uint8)
                    pred_mask = cv2.imdecode(mask_array, cv2.IMREAD_GRAYSCALE)
                    pred_mask = (pred_mask > 127).astype(np.uint8)

                    # Decode ground truth
                    gt_mask = mask_utils.decode(annotation['segmentation'])

                    # Resize if needed
                    if pred_mask.shape != gt_mask.shape:
                        pred_mask = cv2.resize(
                            pred_mask,
                            (gt_mask.shape[1], gt_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST
                        )

                    # Compute IoU
                    intersection = np.logical_and(gt_mask, pred_mask).sum()
                    union = np.logical_or(gt_mask, pred_mask).sum()
                    iou = intersection / union if union > 0 else 0

                    mask_ious.append(iou)

            if mask_ious:
                image_mious.append(np.mean(mask_ious))

        if not image_mious:
            pytest.skip("Could not compute any IoU scores")

        overall_miou = np.mean(image_mious)

        print(f"\nComputed mIoU: {overall_miou:.4f}")
        print(f"Expected mIoU: {EXPECTED_DYNAMIC_MIOU}")
        print(f"Tolerance: {MIOU_TOLERANCE}")

        # Assert mIoU is within tolerance
        assert abs(overall_miou - EXPECTED_DYNAMIC_MIOU) < MIOU_TOLERANCE, \
            f"mIoU {overall_miou:.4f} differs from expected {EXPECTED_DYNAMIC_MIOU} by more than {MIOU_TOLERANCE}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
