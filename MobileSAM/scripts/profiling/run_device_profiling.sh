#!/bin/bash

# Script to run device profiling tests for MobileSAM
# Shows how much of the network runs on iGPU vs CPU

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
MODEL_DIR="$PROJECT_ROOT/../models"
MODEL_PATH="$MODEL_DIR/mobile_sam_onnx_fp32_static.onnx"

echo "=========================================="
echo "MobileSAM Device Profiling Test"
echo "=========================================="
echo "Project Root: $PROJECT_ROOT"
echo "Model Path:   $MODEL_PATH"
echo ""

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    echo "Please run 'make export-onnx-static' first to export the model"
    exit 1
fi

# Check if Python environment is set up
if [ -z "$VIRTUAL_ENV" ]; then
    VENV_PATH="$PROJECT_ROOT/../../venv"
    if [ -d "$VENV_PATH" ]; then
        echo "Activating virtual environment at $VENV_PATH"
        source "$VENV_PATH/bin/activate"
    else
        echo "WARNING: No virtual environment found. Make sure dependencies are installed."
    fi
fi

# Check for required packages
python3 -c "import onnxruntime" 2>/dev/null || {
    echo "ERROR: onnxruntime not installed"
    echo "Please install with: pip install onnxruntime"
    exit 1
}

echo "=========================================="
echo "Running Device Profiling Test"
echo "=========================================="

cd "$PROJECT_ROOT"

# Run profiling test with default settings (fp32, 100 iterations)
echo ""
echo "Test 1: FP32 Precision (Default)"
echo "---"
python3 tests/test_device_profiling.py \
    --model "$MODEL_PATH" \
    -n 100 \
    -o device_profiling_fp32.json

echo ""
echo "=========================================="
echo "Test complete!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - device_profiling_fp32.json"
echo "  - profiling_results/ort_profile*.json"
echo ""
echo "To run with different precision modes:"
echo "  FP16:  python3 tests/test_device_profiling.py --model $MODEL_PATH --fp16"
echo "  BF16:  python3 tests/test_device_profiling.py --model $MODEL_PATH --bf16"
echo "  INT8:  python3 tests/test_device_profiling.py --model $MODEL_PATH --int8"
echo ""
echo "To test all precision modes at once:"
echo "  python3 tests/test_device_profiling.py --model $MODEL_PATH --all-precision"
echo ""
