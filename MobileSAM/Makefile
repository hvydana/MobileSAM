# MobileSAM Makefile for local setup, evaluation, and benchmarking
# Target: AMD ROCm with MIGraphX

# ============================================================================
# Configuration
# ============================================================================
VENV_PATH := $(shell cd .. && pwd)/venv
PYTHON := $(VENV_PATH)/bin/python
PIP := $(VENV_PATH)/bin/pip
SRC_DIR := $(shell pwd)/src
MODELS_DIR := $(shell pwd)/models
SCRIPTS_DIR := $(shell pwd)/scripts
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
	@echo "API Commands:"
	@echo "  run-api           - Run API server locally (port 8000)"
	@echo "  run-api-dev       - Run API with auto-reload for development"
	@echo "  test-api          - Test API endpoint with curl"
	@echo ""
	@echo "Docker Commands:"
	@echo "  docker-build      - Build Docker image (CPU version)"
	@echo "  docker-build-rocm - Build Docker image (ROCm version)"
	@echo "  docker-run        - Run Docker container (CPU version)"
	@echo "  docker-run-rocm   - Run Docker container (ROCm version)"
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
	@echo ""
	@echo "Full Pipeline:"
	@echo "  all               - Run complete pipeline"
	@echo "  clean             - Clean generated files"

# ============================================================================
# API Commands
# ============================================================================
.PHONY: run-api run-api-dev test-api

run-api:
	@echo "Starting MobileSAM API on http://localhost:8000"
	@echo "Docs: http://localhost:8000/docs"
	@echo ""
	SAM_MODEL_DIR=$(MODELS_DIR) $(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

run-api-dev:
	@echo "Starting MobileSAM API in dev mode..."
	SAM_MODEL_DIR=$(MODELS_DIR) $(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

test-api:
	@echo "Testing API endpoint..."
	@echo ""
	@echo "1. Health check:"
	curl -s http://localhost:8000/health | python3 -m json.tool
	@echo ""
	@echo "2. Usage info:"
	curl -s http://localhost:8000/ | python3 -m json.tool
	@echo ""
	@echo "Example predict command:"
	@echo '  curl -X POST http://localhost:8000/predict -F "image=@photo.jpg" -F "x=100" -F "y=150"'
	@echo '  curl -X POST http://localhost:8000/predict/mask -F "image=@photo.jpg" -F "x=100" -F "y=150" -o mask.png'

# ============================================================================
# Docker Commands
# ============================================================================
.PHONY: docker-build docker-build-rocm docker-run docker-run-rocm docker-stop docker-logs docker-shell docker-clean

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
		-v $(MODELS_DIR):/app/models:ro \
		$(DOCKER_IMAGE_CPU)
	@echo "[OK] Container started: $(CONTAINER_NAME_CPU)"
	@echo "API available at http://localhost:8000"

docker-run-rocm: docker-build-rocm
	@echo "Starting Docker container (ROCm version)..."
	@docker stop $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	docker run -d \
		--name $(CONTAINER_NAME_ROCM) \
		-p 8000:8000 \
		-v $(MODELS_DIR):/app/models:ro \
		--device=/dev/kfd \
		--device=/dev/dri \
		--group-add video \
		--group-add render \
		$(DOCKER_IMAGE_ROCM)
	@echo "[OK] Container started: $(CONTAINER_NAME_ROCM)"
	@echo "API available at http://localhost:8000"

docker-stop:
	@echo "Stopping Docker containers..."
	@docker stop $(CONTAINER_NAME_CPU) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_CPU) 2>/dev/null || true
	@docker stop $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	@echo "[OK] Containers stopped"

docker-logs:
	docker logs -f $(CONTAINER_NAME_ROCM) 2>/dev/null || docker logs -f $(CONTAINER_NAME_CPU)

docker-shell:
	docker exec -it $(CONTAINER_NAME_ROCM) /bin/bash 2>/dev/null || docker exec -it $(CONTAINER_NAME_CPU) /bin/bash

docker-clean: docker-stop
	@echo "Removing Docker images..."
	@docker rmi $(DOCKER_IMAGE_CPU) 2>/dev/null || true
	@docker rmi $(DOCKER_IMAGE_ROCM) 2>/dev/null || true
	@echo "[OK] Images removed"

# ============================================================================
# System Checks
# ============================================================================
.PHONY: check-system check-rocm check-migraphx check-gpu

check-system: check-rocm check-migraphx check-gpu
	@echo "[OK] System check complete"

check-rocm:
	@echo "Checking ROCm version..."
	@if [ -f /opt/rocm/.info/version ]; then \
		ROCM_VER=$$(cat /opt/rocm/.info/version); \
		echo "Found ROCm: $$ROCM_VER"; \
	else \
		echo "[WARN] ROCm not found"; \
	fi

check-migraphx:
	@echo "Checking MIGraphX version..."
	@if command -v /opt/rocm/bin/migraphx-driver >/dev/null 2>&1; then \
		/opt/rocm/bin/migraphx-driver --version 2>&1 | head -1; \
	else \
		echo "[WARN] MIGraphX not found"; \
	fi

check-gpu:
	@echo "Checking GPU..."
	@if command -v rocminfo >/dev/null 2>&1; then \
		rocminfo 2>/dev/null | grep -A2 "Agent 2" | head -3 || echo "No GPU found"; \
	else \
		echo "[WARN] rocminfo not found"; \
	fi

# ============================================================================
# Setup
# ============================================================================
.PHONY: setup venv install-deps install-mobilesam

setup: venv install-deps install-mobilesam
	@echo "[OK] Setup complete"

venv:
	@if [ ! -d "$(VENV_PATH)" ]; then \
		python3 -m venv $(VENV_PATH); \
		echo "Created venv at $(VENV_PATH)"; \
	fi

install-deps: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r app/requirements.txt
	$(PIP) install -r requirements.txt 2>/dev/null || true

install-mobilesam: venv
	@if [ -d "$(SRC_DIR)/mobile_sam" ]; then \
		cd $(SRC_DIR)/mobile_sam && $(PIP) install -e . 2>/dev/null || true; \
	fi

# ============================================================================
# ONNX Export
# ============================================================================
.PHONY: export-onnx export-onnx-static

export-onnx:
	@mkdir -p $(MODELS_DIR)
	cd $(SRC_DIR)/mobile_sam && $(PYTHON) ../../scripts/onnx_export.py
	@mv $(SRC_DIR)/mobile_sam/mobile_sam_onnx_fp32.onnx $(MODELS_DIR)/ 2>/dev/null || true
	@echo "[OK] Exported to $(ONNX_MODEL)"

export-onnx-static:
	@mkdir -p $(MODELS_DIR)
	cd $(SRC_DIR)/mobile_sam && $(PYTHON) ../../scripts/onnx_export_static.py
	@mv $(SRC_DIR)/mobile_sam/mobile_sam_onnx_fp32_static.onnx $(MODELS_DIR)/ 2>/dev/null || true
	@echo "[OK] Exported to $(ONNX_MODEL_STATIC)"

# ============================================================================
# Evaluation
# ============================================================================
.PHONY: evaluate evaluate-static

evaluate:
	@mkdir -p $(OUTPUT_DIR)
	$(PYTHON) $(SCRIPTS_DIR)/Model_Evaluation/evaluate_onnx.py \
		--onnx_path $(ONNX_MODEL) \
		--input_dir $(DATASET_DIR) \
		--output_dir $(OUTPUT_DIR)/dynamic

evaluate-static:
	@mkdir -p $(OUTPUT_DIR)
	$(PYTHON) $(SCRIPTS_DIR)/Model_Evaluation/evaluate_onnx_const.py \
		--onnx_path $(ONNX_MODEL_STATIC) \
		--input_dir $(DATASET_DIR) \
		--output_dir $(OUTPUT_DIR)/static

# ============================================================================
# Benchmarking
# ============================================================================
.PHONY: benchmark-all benchmark-fp32 benchmark-fp16 benchmark-bf16 benchmark-int8

benchmark-all: benchmark-fp32 benchmark-fp16 benchmark-bf16 benchmark-int8
	@echo "[OK] All benchmarks complete"
	@cat benchmark_results.json 2>/dev/null || true

benchmark-fp32:
	$(PYTHON) $(SCRIPTS_DIR)/benchmark.py --model $(ONNX_MODEL_STATIC) -n 100

benchmark-fp16:
	$(PYTHON) $(SCRIPTS_DIR)/benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype fp16

benchmark-bf16:
	$(PYTHON) $(SCRIPTS_DIR)/benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype bf16

benchmark-int8:
	$(PYTHON) $(SCRIPTS_DIR)/benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype int8

# ============================================================================
# Cleanup
# ============================================================================
.PHONY: all clean

all: check-system setup export-onnx-static benchmark-all
	@echo "[OK] Pipeline complete"

clean:
	rm -rf $(OUTPUT_DIR)
	rm -f benchmark_results.json
	rm -f *.json
	rm -rf __pycache__ app/__pycache__ app/*/__pycache__
	@echo "[OK] Clean complete"
