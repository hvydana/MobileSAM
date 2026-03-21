"""Pytest configuration and fixtures"""

import pytest
import numpy as np
import cv2


@pytest.fixture
def sample_image(tmp_path):
    """Create a sample test image with a white circle"""
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(img, (256, 256), 100, (255, 255, 255), -1)
    filepath = tmp_path / "test.png"
    cv2.imwrite(str(filepath), img)
    return filepath
