"""Print ONNX Runtime execution providers (for GPU_SETUP / METRICS_README)."""
import onnxruntime as ort

if __name__ == "__main__":
    print("Available providers:", ort.get_available_providers())
