"""Test that all required packages import correctly"""

import pytest


def test_torch_import():
    import torch
    assert torch.__version__


def test_onnxruntime_import():
    import onnxruntime as ort
    assert ort.__version__
    providers = ort.get_available_providers()
    assert 'CPUExecutionProvider' in providers


def test_cv2_import():
    import cv2
    assert cv2.__version__


def test_fastapi_import():
    import fastapi
    assert fastapi.__version__


def test_numpy_import():
    import numpy as np
    assert np.__version__


def test_app_imports():
    """Test that app modules can be imported"""
    from app.config import settings
    assert settings.port == 8000

    from app.services.model import SAMModel
    assert SAMModel is not None
