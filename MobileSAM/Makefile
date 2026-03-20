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

# Docker configuration
DOCKER_IMAGE_CPU := mobilesam-api:cpu
DOCKER_IMAGE_ROCM := mobilesam-api:rocm
CONTAINER_NAME_CPU := mobilesam-api-cpu
CONTAINER_NAME_ROCM := mobilesam-api-rocm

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
	@echo "Docker Commands:"
	@echo "  docker-build      - Build Docker image (CPU version)"
	@echo "  docker-build-rocm - Build Docker image (ROCm version)"
	@echo "  docker-run        - Run Docker container (CPU version)"
	@echo "  docker-run-rocm   - Run Docker container (ROCm version)"
	@echo "  docker-test       - Run tests in Docker container"
	@echo "  docker-stop       - Stop and remove Docker container"
	@echo "  docker-logs       - View Docker container logs"
	@echo "  docker-shell      - Open shell in running container"
	@echo "  docker-clean      - Remove Docker images and containers"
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
	@echo "Metrics:"
	@echo "  metrics              - Extract metrics and update METRICS_TABLE.md"
	@echo "  extract-metrics      - Extract metrics from benchmarks to JSON"
	@echo "  update-metrics-table - Update METRICS_TABLE.md from metrics_summary.json"
	@echo "  parse-html-reference - Parse HTML report to MODEL_REFERENCE.md"
	@echo ""
	@echo "Device Profiling (ONNXRuntime - requires onnxruntime-rocm):"
	@echo "  profile-device         - Profile GPU vs CPU usage (fp32)"
	@echo "  profile-device-all     - Profile all precision modes"
	@echo "  profile-device-fp16    - Profile GPU vs CPU usage (fp16)"
	@echo "  profile-device-bf16    - Profile GPU vs CPU usage (bf16)"
	@echo "  profile-device-int8    - Profile GPU vs CPU usage (int8)"
	@echo ""
	@echo "Device Profiling (MIGraphX - direct GPU profiling):"
	@echo "  profile-migraphx       - Profile with MIGraphX driver (fp32)"
	@echo "  profile-migraphx-fp16  - Profile with MIGraphX driver (fp16)"
	@echo "  profile-migraphx-int8  - Profile with MIGraphX driver (int8)"
	@echo ""
	@echo "Full Pipeline:"
	@echo "  all               - Run complete pipeline (check, setup, export, eval, bench)"
	@echo "  clean             - Clean generated files"

# ============================================================================
# Docker Commands
# ============================================================================
.PHONY: docker-build docker-build-rocm docker-run docker-run-rocm docker-test docker-stop docker-logs docker-shell docker-clean

docker-build:
	@echo "Building Docker image (CPU version)..."
	docker build -f Dockerfile.cpu -t $(DOCKER_IMAGE_CPU) .
	@echo "[OK] Docker image built: $(DOCKER_IMAGE_CPU)"

docker-build-rocm:
	@echo "Building Docker image (ROCm version)..."
	docker build -f Dockerfile -t $(DOCKER_IMAGE_ROCM) .
	@echo "[OK] Docker image built: $(DOCKER_IMAGE_ROCM)"

docker-run: docker-build
	@echo "Starting Docker container (CPU version)..."
	@docker stop $(CONTAINER_NAME_CPU) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_CPU) 2>/dev/null || true
	docker run -d \
		--name $(CONTAINER_NAME_CPU) \
		-p 8000:8000 \
		-v $(MODELS_DIR):/app/models:rw \
		$(DOCKER_IMAGE_CPU)
	@echo "[OK] Container started: $(CONTAINER_NAME_CPU)"
	@echo "Waiting for container to be ready..."
	@sleep 10
	@docker exec $(CONTAINER_NAME_CPU) curl -f http://localhost:8000/health && echo "[OK] API is healthy" || echo "[WARN] Health check failed"

docker-run-rocm: docker-build-rocm
	@echo "Starting Docker container (ROCm version)..."
	@docker stop $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	docker run -d \
		--name $(CONTAINER_NAME_ROCM) \
		-p 8001:8000 \
		-v $(MODELS_DIR):/app/models:rw \
		--device=/dev/kfd \
		--device=/dev/dri \
		--group-add video \
		--cap-add=SYS_PTRACE \
		--security-opt seccomp=unconfined \
		$(DOCKER_IMAGE_ROCM)
	@echo "[OK] Container started: $(CONTAINER_NAME_ROCM)"
	@echo "Waiting for container to be ready..."
	@sleep 10
	@docker exec $(CONTAINER_NAME_ROCM) curl -f http://localhost:8000/health && echo "[OK] API is healthy" || echo "[WARN] Health check failed"

docker-test:
	@echo "Running tests in Docker container..."
	@if ! docker ps | grep -q $(CONTAINER_NAME_CPU); then \
		echo "[ERROR] Container $(CONTAINER_NAME_CPU) is not running. Run 'make docker-run' first."; \
		exit 1; \
	fi
	docker exec $(CONTAINER_NAME_CPU) pytest /app/tests/ -v

docker-stop:
	@echo "Stopping Docker containers..."
	@docker stop $(CONTAINER_NAME_CPU) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_CPU) 2>/dev/null || true
	@docker stop $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	@echo "[OK] Containers stopped and removed"

docker-logs:
	@echo "Showing logs from $(CONTAINER_NAME_CPU)..."
	docker logs -f $(CONTAINER_NAME_CPU)

docker-shell:
	@echo "Opening shell in $(CONTAINER_NAME_CPU)..."
	docker exec -it $(CONTAINER_NAME_CPU) /bin/bash

docker-clean: docker-stop
	@echo "Cleaning Docker images and containers..."
	@docker rmi $(DOCKER_IMAGE_CPU) 2>/dev/null || true
	@docker rmi $(DOCKER_IMAGE_ROCM) 2>/dev/null || true
	@echo "[OK] Docker images removed"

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
# Metrics Extraction
# ============================================================================
.PHONY: metrics extract-metrics update-metrics-table parse-html-reference

metrics: extract-metrics update-metrics-table

extract-metrics:
	@echo "Extracting performance metrics..."
	$(PYTHON) extract_metrics.py --base-dir . --output metrics_summary.json

update-metrics-table: extract-metrics
	@echo "Updating METRICS_TABLE.md..."
	$(PYTHON) update_metrics_table.py --input metrics_summary.json --output ../METRICS_TABLE.md

parse-html-reference:
	@echo "Parsing HTML regression report..."
	@if [ ! -f "../combined_all_backends 9.html" ]; then \
		echo "[ERROR] HTML report not found. Expected at ../combined_all_backends 9.html"; \
		exit 1; \
	fi
	$(PYTHON) parse_html_metrics.py --html "../combined_all_backends 9.html" --output ../MODEL_REFERENCE.md --json ../model_metrics.json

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
# Device Profiling - MIGraphX Driver (Direct GPU profiling)
# ============================================================================
.PHONY: profile-migraphx profile-migraphx-fp32 profile-migraphx-fp16 profile-migraphx-int8

profile-migraphx: profile-migraphx-fp32

profile-migraphx-fp32:
	@echo "Profiling with MIGraphX driver (fp32)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) tests/test_migraphx_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 -o migraphx_profile_fp32.json

profile-migraphx-fp16:
	@echo "Profiling with MIGraphX driver (fp16)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) tests/test_migraphx_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 --fp16 -o migraphx_profile_fp16.json

profile-migraphx-int8:
	@echo "Profiling with MIGraphX driver (int8)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) tests/test_migraphx_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 --int8 -o migraphx_profile_int8.json

# ============================================================================
# Device Profiling - ONNXRuntime (Requires onnxruntime-rocm)
# ============================================================================
.PHONY: profile-device profile-device-all profile-device-fp32 profile-device-fp16 profile-device-bf16 profile-device-int8

profile-device: profile-device-fp32

profile-device-fp32:
	@echo "Profiling device usage (fp32)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) tests/test_device_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 -o device_profiling_fp32.json

profile-device-fp16:
	@echo "Profiling device usage (fp16)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) tests/test_device_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 --fp16 -o device_profiling_fp16.json

profile-device-bf16:
	@echo "Profiling device usage (bf16)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) tests/test_device_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 --bf16 -o device_profiling_bf16.json

profile-device-int8:
	@echo "Profiling device usage (int8)..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) tests/test_device_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 --int8 -o device_profiling_int8.json

profile-device-all:
	@echo "Profiling all precision modes..."
	@if [ ! -f "$(ONNX_MODEL_STATIC)" ]; then \
		echo "[ERROR] Static ONNX model not found. Run 'make export-onnx-static' first."; \
		exit 1; \
	fi
	$(PYTHON) tests/test_device_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 --all-precision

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
	rm -f device_profiling_*.json
	rm -f migraphx_profile_*.json
	rm -f metrics_summary.json
	rm -rf profiling_results
	rm -rf __pycache__
	rm -rf $(MOBILESAM_DIR)/*.egg-info
	@echo "Clean complete"
