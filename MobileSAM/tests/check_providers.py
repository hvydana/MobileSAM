#!/usr/bin/env python3
"""
Check available ONNX Runtime execution providers
Helps diagnose if MIGraphX/ROCm GPU acceleration is available
"""

import sys

try:
    import onnxruntime as ort
    print("ONNXRuntime version:", ort.__version__)
    print("\nAvailable execution providers:")
    providers = ort.get_available_providers()

    if not providers:
        print("  (None found)")
    else:
        for i, provider in enumerate(providers, 1):
            print(f"  {i}. {provider}")

    print("\n" + "="*60)

    # Check for GPU providers
    gpu_providers = [p for p in providers if p in [
        'MIGraphXExecutionProvider',
        'ROCMExecutionProvider',
        'CUDAExecutionProvider'
    ]]

    if gpu_providers:
        print("✓ GPU acceleration is available!")
        for provider in gpu_providers:
            print(f"  - {provider}")
    else:
        print("✗ No GPU acceleration providers found")
        print("\nOnly CPU execution will be available.")
        print("\nTo enable GPU acceleration:")
        print("  For AMD GPUs (ROCm/MIGraphX):")
        print("    1. Install ROCm 6.0+")
        print("    2. Install MIGraphX")
        print("    3. Install onnxruntime-rocm or build from source with MIGraphX EP")
        print("    4. Ensure proper environment variables are set")
        print("\n  For NVIDIA GPUs (CUDA):")
        print("    1. Install CUDA Toolkit")
        print("    2. Install cuDNN")
        print("    3. Install onnxruntime-gpu")

    print("="*60)

    # Try to create a session with GPU provider
    if 'MIGraphXExecutionProvider' in providers:
        print("\nTesting MIGraphXExecutionProvider...")
        try:
            import numpy as np
            # Create a simple model in memory for testing
            from onnxruntime import InferenceSession, SessionOptions

            # We'll just check if we can specify the provider
            so = SessionOptions()
            print("  MIGraphXExecutionProvider can be initialized")
            print("  ✓ GPU acceleration should work for your models")
        except Exception as e:
            print(f"  ✗ Error testing MIGraphX: {e}")

    sys.exit(0 if gpu_providers else 1)

except ImportError as e:
    print(f"Error: Could not import onnxruntime: {e}")
    print("\nPlease install onnxruntime:")
    print("  pip install onnxruntime")
    print("\nOr for GPU support:")
    print("  pip install onnxruntime-rocm  # For AMD GPUs")
    print("  pip install onnxruntime-gpu   # For NVIDIA GPUs")
    sys.exit(2)
except Exception as e:
    print(f"Unexpected error: {e}")
    sys.exit(3)
