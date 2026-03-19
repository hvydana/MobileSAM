# MobileSAM Makefile for local setup, evaluation, and benchmarking
# Target: AMD ROCm with MIGraphX

# ============================================================================
# Configuration
# ============================================================================
VENV_PATH := $(shell cd .. && pwd)/venv
PYTHON := $(VENV_PATH)/bin/python
PIP := $(VENV_PATH)/bin/pip
MOBILESAM_DIR := $(shell pwd)/MobileSAM
MODELS_DIR := $(shell pwd)/models
DATASET_DIR := $(shell cd .. && pwd)/dataset/sa1b_1-10
OUTPUT_DIR := $(shell pwd)/evaluation_results

# Expected versions
EXPECTED_ROCM_VERSION := 7.2.0
EXPECTED_MIGRAPHX_VERSION := 2.15.0

# Model paths
ONNX_MODEL := $(MODELS_DIR)/mobile_sam_onnx_fp32.onnx
ONNX_MODEL_STATIC := $(MODELS_DIR)/mobile_sam_onnx_fp32_static.onnx

# ============================================================================
# Help
# ============================================================================
.PHONY: help
help:
	@echo "MobileSAM Makefile - Local Setup & Benchmarking"
	@echo ""
	@echo "Usage: make <target>"
	@echo ""
	@echo "System Check:"
	@echo "  check-system      - Verify ROCm and MIGraphX versions"
	@echo "  check-rocm        - Check ROCm version"
	@echo "  check-migraphx    - Check MIGraphX version"
	@echo "  check-gpu         - Check GPU detection"
	@echo ""
	@echo "Setup:"
	@echo "  setup             - Complete setup (venv + install deps)"
	@echo "  venv              - Create/activate virtual environment"
	@echo "  install-deps      - Install Python dependencies"
	@echo "  install-mobilesam - Install MobileSAM package"
	@echo ""
	@echo "Export:"
	@echo "  export-onnx       - Export MobileSAM to ONNX (dynamic)"
	@echo "  export-onnx-static - Export MobileSAM to ONNX (static)"
	@echo ""
	@echo "Evaluation:"
	@echo "  evaluate          - Run mIoU evaluation on SA-1B subset"
	@echo "  evaluate-static   - Run mIoU evaluation with static model"
	@echo ""
	@echo "Benchmarking:"
	@echo "  benchmark-all     - Run all benchmarks (fp32, fp16, bf16, int8)"
	@echo "  benchmark-fp32    - Benchmark fp32 model"
	@echo "  benchmark-fp16    - Benchmark fp16 quantized model"
	@echo "  benchmark-bf16    - Benchmark bf16 quantized model"
	@echo "  benchmark-int8    - Benchmark int8 quantized model"
	@echo "  benchmark-migraphx-driver - Benchmark using migraphx-driver"
	@echo ""
	@echo "Full Pipeline:"
	@echo "  all               - Run complete pipeline (check, setup, export, eval, bench)"
	@echo "  clean             - Clean generated files"

# ============================================================================
# System Checks
# ============================================================================
.PHONY: check-system check-rocm check-migraphx check-gpu

check-system: check-rocm check-migraphx check-gpu
	@echo ""
	@echo "=========================================="
	@echo "System check complete!"
	@echo "=========================================="

check-rocm:
	@echo "Checking ROCm version..."
	@if [ -f /opt/rocm/.info/version ]; then \
		ROCM_VER=$$(cat /opt/rocm/.info/version); \
		echo "Found ROCm version: $$ROCM_VER"; \
		if [ "$$ROCM_VER" = "$(EXPECTED_ROCM_VERSION)" ]; then \
			echo "[OK] ROCm version matches expected ($(EXPECTED_ROCM_VERSION))"; \
		else \
			echo "[WARN] ROCm version mismatch. Expected: $(EXPECTED_ROCM_VERSION), Found: $$ROCM_VER"; \
		fi; \
	else \
		echo "[ERROR] ROCm not found at /opt/rocm"; \
		exit 1; \
	fi

check-migraphx:
	@echo "Checking MIGraphX version..."
	@if command -v /opt/rocm/bin/migraphx-driver >/dev/null 2>&1; then \
		MIGRAPHX_VER=$$(/opt/rocm/bin/migraphx-driver --version 2>&1 | grep -oP 'MIGraphX Version: \K[0-9]+\.[0-9]+\.[0-9]+'); \
		echo "Found MIGraphX version: $$MIGRAPHX_VER"; \
		if [ "$$MIGRAPHX_VER" = "$(EXPECTED_MIGRAPHX_VERSION)" ]; then \
			echo "[OK] MIGraphX version matches expected ($(EXPECTED_MIGRAPHX_VERSION))"; \
		else \
			echo "[WARN] MIGraphX version mismatch. Expected: $(EXPECTED_MIGRAPHX_VERSION), Found: $$MIGRAPHX_VER"; \
		fi; \
	else \
		echo "[ERROR] migraphx-driver not found"; \
		exit 1; \
	fi

check-gpu:
	@echo "Checking GPU detection..."
	@if command -v rocminfo >/dev/null 2>&1; then \
		GPU_NAME=$$(rocminfo 2>/dev/null | grep -A5 "Agent 2" | grep "Marketing Name" | cut -d: -f2 | xargs); \
		GPU_ARCH=$$(rocminfo 2>/dev/null | grep -A5 "Agent 2" | grep "Name:" | head -1 | cut -d: -f2 | xargs); \
		if [ -n "$$GPU_NAME" ]; then \
			echo "[OK] GPU detected: $$GPU_NAME ($$GPU_ARCH)"; \
		else \
			echo "[WARN] No GPU agent found in rocminfo"; \
		fi; \
	else \
		echo "[ERROR] rocminfo not found"; \
		exit 1; \
	fi

# ============================================================================
# Setup
# ============================================================================
.PHONY: setup venv install-deps install-mobilesam

setup: venv install-deps install-mobilesam
	@echo ""
	@echo "=========================================="
	@echo "Setup complete!"
	@echo "=========================================="

venv:
	@echo "Setting up virtual environment..."
	@if [ ! -d "$(VENV_PATH)" ]; then \
		python3 -m venv $(VENV_PATH); \
		echo "Virtual environment created at $(VENV_PATH)"; \
	else \
		echo "Virtual environment already exists at $(VENV_PATH)"; \
	fi
	@echo "To activate manually: source $(VENV_PATH)/bin/activate"

install-deps: venv
	@echo "Installing Python dependencies..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "Dependencies installed successfully"

install-mobilesam: venv
	@echo "Installing MobileSAM package..."
	@if [ -d "$(MOBILESAM_DIR)" ]; then \
		cd $(MOBILESAM_DIR) && $(PIP) install -e .; \
		echo "MobileSAM installed successfully"; \
	else \
		echo "[ERROR] MobileSAM directory not found at $(MOBILESAM_DIR)"; \
		exit 1; \
	fi

# ============================================================================
# ONNX Export
# ============================================================================
.PHONY: export-onnx export-onnx-static

export-onnx: install-mobilesam
	@echo "Exporting MobileSAM to ONNX (dynamic)..."
	@mkdir -p $(MODELS_DIR)
	cd $(MOBILESAM_DIR) && $(PYTHON) ../onnx_export.py
	@if [ -f "$(MOBILESAM_DIR)/mobile_sam_onnx_fp32.onnx" ]; then \
		mv $(MOBILESAM_DIR)/mobile_sam_onnx_fp32.onnx $(MODELS_DIR)/; \
		echo "[OK] ONNX model exported to $(ONNX_MODEL)"; \
	fi

export-onnx-static: install-mobilesam
	@echo "Exporting MobileSAM to ONNX (static)..."
	@mkdir -p $(MODELS_DIR)
	cd $(MOBILESAM_DIR) && $(PYTHON) ../onnx_export_static.py
	@if [ -f "$(MOBILESAM_DIR)/mobile_sam_onnx_fp32_static.onnx" ]; then \
		mv $(MOBILESAM_DIR)/mobile_sam_onnx_fp32_static.onnx $(MODELS_DIR)/; \
		echo "[OK] Static ONNX model exported to $(ONNX_MODEL_STATIC)"; \
	fi

# ============================================================================
# Evaluation
# ============================================================================
.PHONY: evaluate evaluate-static

evaluate: install-mobilesam
	@echo "Running mIoU evaluation with dynamic ONNX model..."
	@mkdir -p $(OUTPUT_DIR)
	@if [ ! -f "$(ONNX_MODEL)" ]; then \
		echo "[ERROR] ONNX model not found. Run 'make export-onnx' first."; \
		exit 1; \
	fi
	@if [ ! -d "$(DATASET_DIR)" ]; then \
		echo "[ERROR] Dataset not found at $(DATASET_DIR)"; \
		exit 1; \
	fi
	cd $(MOBILESAM_DIR) && $(PYTHON) ../Model_Evaluation/evaluate_onnx.py \
		--onnx_path $(ONNX_MODEL) \
		--input_dir $(DATASET_DIR) \
		--output_dir $(OUTPUT_DIR)/dynamic
	@echo ""
	@echo "Expected mIoU: ~0.57"

evaluate-static: install-mobilesam
	@echo "Running mIoU evaluation with static ONNX model..."
	@mkdir -p $(OUTPUT_DIR)
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	@if [ ! -d "$(DATASET_DIR)" ]; then \
		echo "[ERROR] Dataset not found at $(DATASET_DIR)"; \
		exit 1; \
	fi
	cd $(MOBILESAM_DIR) && $(PYTHON) ../Model_Evaluation/evaluate_onnx_const.py \
		--onnx_path $(ONNX_MODEL_STATIC) \
		--input_dir $(DATASET_DIR) \
		--output_dir $(OUTPUT_DIR)/static
	@echo ""
	@echo "Expected mIoU: ~0.41"

# ============================================================================
# Benchmarking (MIGraphXEP + ONNXRuntime)
# ============================================================================
.PHONY: benchmark-all benchmark-fp32 benchmark-fp16 benchmark-bf16 benchmark-int8

benchmark-all: benchmark-fp32 benchmark-fp16 benchmark-bf16 benchmark-int8
	@echo ""
	@echo "=========================================="
	@echo "All benchmarks completed!"
	@echo "Results saved to benchmark_results.json"
	@echo "=========================================="
	@cat benchmark_results.json 2>/dev/null || true

benchmark-fp32:
	@echo "Benchmarking MobileSAM (fp32)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) benchmark.py --model $(ONNX_MODEL_STATIC) -n 100

benchmark-fp16:
	@echo "Benchmarking MobileSAM (fp16)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype fp16

benchmark-bf16:
	@echo "Benchmarking MobileSAM (bf16)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype bf16

benchmark-int8:
	@echo "Benchmarking MobileSAM (int8)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype int8

# ============================================================================
# Benchmarking (MIGraphX Driver - Direct)
# ============================================================================
.PHONY: benchmark-migraphx-driver benchmark-migraphx-fp32 benchmark-migraphx-fp16 benchmark-migraphx-bf16 benchmark-migraphx-int8

benchmark-migraphx-driver: benchmark-migraphx-fp32 benchmark-migraphx-fp16 benchmark-migraphx-bf16 benchmark-migraphx-int8
	@echo ""
	@echo "=========================================="
	@echo "MIGraphX driver benchmarks completed!"
	@echo "=========================================="

benchmark-migraphx-fp32:
	@echo "Benchmarking with migraphx-driver (fp32)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	/opt/rocm/bin/migraphx-driver perf --onnx $(ONNX_MODEL_STATIC) -n 100

benchmark-migraphx-fp16:
	@echo "Benchmarking with migraphx-driver (fp16)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	/opt/rocm/bin/migraphx-driver perf --onnx $(ONNX_MODEL_STATIC) -n 100 --fp16

benchmark-migraphx-bf16:
	@echo "Benchmarking with migraphx-driver (bf16)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	/opt/rocm/bin/migraphx-driver perf --onnx $(ONNX_MODEL_STATIC) -n 100 --bf16

benchmark-migraphx-int8:
	@echo "Benchmarking with migraphx-driver (int8)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	/opt/rocm/bin/migraphx-driver perf --onnx $(ONNX_MODEL_STATIC) -n 100 --int8

# ============================================================================
# Full Pipeline
# ============================================================================
.PHONY: all clean

all: check-system setup export-onnx export-onnx-static evaluate evaluate-static benchmark-all
	@echo ""
	@echo "=========================================="
	@echo "Full pipeline completed!"
	@echo "=========================================="
	@echo ""
	@echo "Expected Results (from README):"
	@echo ""
	@echo "Evaluation:"
	@echo "  Dynamic ONNX: ~0.57 mIoU"
	@echo "  Static ONNX:  ~0.41 mIoU"
	@echo ""
	@echo "MIGraphXEP + ONNXRuntime (static model):"
	@echo "  | Precision | Throughput (inf/s) | Latency (ms) |"
	@echo "  |-----------|-------------------|--------------|"
	@echo "  | int8      | 278.32            | 3.59         |"
	@echo "  | fp16      | 461.82            | 2.17         |"
	@echo "  | bf16      | 439.77            | 2.27         |"
	@echo "  | fp32      | 268.06            | 3.73         |"

clean:
	@echo "Cleaning generated files..."
	rm -rf $(OUTPUT_DIR)
	rm -f benchmark_results.json
	rm -rf __pycache__
	rm -rf $(MOBILESAM_DIR)/*.egg-info
	@echo "Clean complete"
