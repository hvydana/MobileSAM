# MobileSAM Makefile
# Target: AMD ROCm 7.2.0 with MIGraphX 2.15.0

# ============================================================================
# Configuration
# ============================================================================
VENV_PATH := $(shell cd .. && pwd)/venv
PYTHON := $(VENV_PATH)/bin/python
PIP := $(VENV_PATH)/bin/pip
PYTEST := $(VENV_PATH)/bin/pytest

PROJECT_DIR := $(shell pwd)
MODELS_DIR := $(PROJECT_DIR)/models
SCRIPTS_DIR := $(PROJECT_DIR)/scripts
TESTS_DIR := $(PROJECT_DIR)/tests
DATASET_DIR := $(shell cd .. && pwd)/dataset/sa1b_1-10
OUTPUT_DIR := $(PROJECT_DIR)/evaluation_results

# Docker configuration
DOCKER_IMAGE_CPU := mobilesam-api:cpu
DOCKER_IMAGE_ROCM := mobilesam-api:rocm
CONTAINER_NAME_CPU := mobilesam-api-cpu
CONTAINER_NAME_ROCM := mobilesam-api-rocm

# Model paths
ONNX_MODEL := $(MODELS_DIR)/mobile_sam_onnx_fp32.onnx
ONNX_MODEL_STATIC := $(MODELS_DIR)/mobile_sam_onnx_fp32_static.onnx

# Docs / metrics (repo root = parent of this Makefile directory)
DOCS_DIR := $(PROJECT_DIR)/docs
REPO_ROOT := $(shell cd $(PROJECT_DIR)/.. && pwd)
METRICS_TABLE_MD := $(REPO_ROOT)/METRICS_TABLE.md

# ============================================================================
# Help
# ============================================================================
.PHONY: help
help:
	@echo "MobileSAM Makefile"
	@echo ""
	@echo "Setup & Install:"
	@echo "  setup             - Create venv and install all dependencies"
	@echo "  install           - Install dependencies only"
	@echo "  check-system      - Verify ROCm/MIGraphX/GPU"
	@echo ""
	@echo "Testing:"
	@echo "  test              - Run all tests (imports + API via TestClient)"
	@echo "  test-unit         - Same as test"
	@echo "  test-api          - API tests only (TestClient; no server)"
	@echo "  test-quick        - Quick smoke test"
	@echo ""
	@echo "API Server:"
	@echo "  run               - Run API server (port 8000)"
	@echo "  run-dev           - Run with auto-reload"
	@echo "  curl-test         - Test endpoints with curl"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build      - Build CPU image"
	@echo "  docker-build-rocm - Build ROCm image"
	@echo "  docker-run        - Run CPU container"
	@echo "  docker-run-rocm   - Run ROCm container"
	@echo "  docker-stop       - Stop containers"
	@echo "  docker-logs       - View logs"
	@echo ""
	@echo "Models:"
	@echo "  export-onnx       - Export to ONNX (dynamic)"
	@echo "  export-onnx-static - Export to ONNX (static batch)"
	@echo ""
	@echo "Benchmarking:"
	@echo "  benchmark         - Run fp32 benchmark"
	@echo "  benchmark-all     - Run all precision benchmarks"
	@echo ""
	@echo "Profiling:"
	@echo "  profile           - Run device profiling (ONNXRuntime)"
	@echo "  profile-migraphx  - MIGraphX FP32 profile -> docs/migraphx_profile_fp32.json"
	@echo "  profile-migraphx-all - FP32 + FP16 + INT8 MIGraphX profiles -> docs/"
	@echo ""
	@echo "Metrics (METRICS_TABLE.md):"
	@echo "  extract-metrics   - Build docs/metrics_summary.json from benchmarks + profiles"
	@echo "  update-metrics-table - Regenerate ../METRICS_TABLE.md from JSON"
	@echo "  metrics           - extract-metrics + update-metrics-table"
	@echo ""
	@echo "New hardware (full stack):"
	@echo "  hardware-pipeline - check-system, benchmark-all, profile-migraphx-all, metrics"
	@echo "                      (run export-onnx-static first if ONNX not built yet)"
	@echo ""
	@echo "Cleanup:"
	@echo "  clean             - Remove generated files"
	@echo "  clean-all         - Remove all generated files and caches"

# ============================================================================
# Setup
# ============================================================================
.PHONY: setup install check-system check-rocm check-migraphx check-gpu

setup: $(VENV_PATH) install
	@echo "[OK] Setup complete"

$(VENV_PATH):
	python3 -m venv $(VENV_PATH)
	$(PIP) install --upgrade pip

install:
	$(PIP) install -r requirements.txt
	@if [ -d "$(PROJECT_DIR)/src/MobileSAM" ]; then \
		cd $(PROJECT_DIR)/src/MobileSAM && $(PIP) install -e . 2>/dev/null || true; \
	fi

check-system: check-rocm check-migraphx check-gpu
	@echo "[OK] System check complete"

check-rocm:
	@echo "ROCm version:"
	@cat /opt/rocm/.info/version 2>/dev/null || echo "  Not found"

check-migraphx:
	@echo "MIGraphX version:"
	@/opt/rocm/bin/migraphx-driver --version 2>&1 | head -1 || echo "  Not found"

check-gpu:
	@echo "GPU:"
	@rocminfo 2>/dev/null | grep -E "Name:.*gfx" | head -1 || echo "  Not found"

# ============================================================================
# Testing
# ============================================================================
.PHONY: test test-unit test-api test-quick

test: test-unit
	@echo "[OK] All tests passed"

test-unit:
	@echo "Running tests..."
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest $(TESTS_DIR) -v -x

test-api:
	@echo "Running API tests (in-process TestClient)..."
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest $(TESTS_DIR)/test_api.py -v

test-quick:
	@echo "Quick smoke test..."
	$(PYTHON) -c "import onnxruntime; print('onnxruntime:', onnxruntime.__version__)"
	$(PYTHON) -c "import torch; print('torch:', torch.__version__)"
	$(PYTHON) -c "import fastapi; print('fastapi:', fastapi.__version__)"
	$(PYTHON) -c "import cv2; print('opencv:', cv2.__version__)"
	@echo "[OK] All imports working"

# ============================================================================
# API Server
# ============================================================================
.PHONY: run run-dev curl-test

run:
	@echo "Starting MobileSAM API on http://localhost:8000"
	@echo "Docs: http://localhost:8000/docs"
	SAM_MODEL_DIR=$(MODELS_DIR) $(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

run-dev:
	SAM_MODEL_DIR=$(MODELS_DIR) $(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

curl-test:
	@echo "Health check:"
	@curl -s http://localhost:8000/health | $(PYTHON) -m json.tool
	@echo ""
	@echo "Root:"
	@curl -s http://localhost:8000/ | $(PYTHON) -m json.tool

# ============================================================================
# Docker
# ============================================================================
.PHONY: docker-build docker-build-rocm docker-run docker-run-rocm docker-stop docker-logs docker-shell docker-clean

docker-build:
	docker build -f Dockerfile.cpu -t $(DOCKER_IMAGE_CPU) .

docker-build-rocm:
	docker build -f Dockerfile -t $(DOCKER_IMAGE_ROCM) .

docker-run: docker-build
	@docker stop $(CONTAINER_NAME_CPU) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_CPU) 2>/dev/null || true
	docker run -d --name $(CONTAINER_NAME_CPU) -p 8000:8000 -v $(MODELS_DIR):/app/models:ro $(DOCKER_IMAGE_CPU)
	@echo "API: http://localhost:8000"

docker-run-rocm: docker-build-rocm
	@docker stop $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	docker run -d --name $(CONTAINER_NAME_ROCM) -p 8000:8000 \
		-v $(MODELS_DIR):/app/models:ro \
		--device=/dev/kfd --device=/dev/dri \
		--group-add video --group-add render \
		$(DOCKER_IMAGE_ROCM)
	@echo "API: http://localhost:8000"

docker-stop:
	@docker stop $(CONTAINER_NAME_CPU) $(CONTAINER_NAME_ROCM) 2>/dev/null || true
	@docker rm $(CONTAINER_NAME_CPU) $(CONTAINER_NAME_ROCM) 2>/dev/null || true

docker-logs:
	docker logs -f $(CONTAINER_NAME_ROCM) 2>/dev/null || docker logs -f $(CONTAINER_NAME_CPU)

docker-shell:
	docker exec -it $(CONTAINER_NAME_ROCM) /bin/bash 2>/dev/null || docker exec -it $(CONTAINER_NAME_CPU) /bin/bash

docker-clean: docker-stop
	@docker rmi $(DOCKER_IMAGE_CPU) $(DOCKER_IMAGE_ROCM) 2>/dev/null || true

# ============================================================================
# ONNX Export
# ============================================================================
.PHONY: export-onnx export-onnx-static

export-onnx:
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) $(SCRIPTS_DIR)/onnx_export.py
	@echo "[OK] Exported $(ONNX_MODEL)"

export-onnx-static:
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) $(SCRIPTS_DIR)/onnx_export_static.py
	@echo "[OK] Exported $(ONNX_MODEL_STATIC)"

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
.PHONY: benchmark benchmark-all benchmark-fp32 benchmark-fp16 benchmark-bf16 benchmark-int8

benchmark: benchmark-fp32

benchmark-all: benchmark-fp32 benchmark-fp16 benchmark-bf16 benchmark-int8
	@echo "[OK] All benchmarks complete"

benchmark-fp32:
	$(PYTHON) $(SCRIPTS_DIR)/benchmark.py --model $(ONNX_MODEL_STATIC) -n 100

benchmark-fp16:
	$(PYTHON) $(SCRIPTS_DIR)/benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype fp16

benchmark-bf16:
	$(PYTHON) $(SCRIPTS_DIR)/benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype bf16

benchmark-int8:
	$(PYTHON) $(SCRIPTS_DIR)/benchmark.py --model $(ONNX_MODEL_STATIC) -n 100 --autoquant 1 --quant_datatype int8

# ============================================================================
# Profiling
# ============================================================================
.PHONY: profile profile-migraphx profile-migraphx-fp16 profile-migraphx-int8 profile-migraphx-all

profile:
	$(PYTHON) $(SCRIPTS_DIR)/profiling/device_profiling.py --model $(ONNX_MODEL_STATIC)

profile-migraphx:
	@mkdir -p $(DOCS_DIR)
	$(PYTHON) $(SCRIPTS_DIR)/profiling/migraphx_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 -o $(DOCS_DIR)/migraphx_profile_fp32.json

profile-migraphx-fp16:
	@mkdir -p $(DOCS_DIR)
	$(PYTHON) $(SCRIPTS_DIR)/profiling/migraphx_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 --fp16 -o $(DOCS_DIR)/migraphx_profile_fp16.json

profile-migraphx-int8:
	@mkdir -p $(DOCS_DIR)
	$(PYTHON) $(SCRIPTS_DIR)/profiling/migraphx_profiling.py --model $(ONNX_MODEL_STATIC) -n 100 --int8 -o $(DOCS_DIR)/migraphx_profile_int8.json

profile-migraphx-all: profile-migraphx profile-migraphx-fp16 profile-migraphx-int8
	@echo "[OK] MIGraphX profiles written under $(DOCS_DIR)/"

# ============================================================================
# Metrics (see docs/METRICS_README.md)
# ============================================================================
.PHONY: extract-metrics update-metrics-table metrics hardware-pipeline

extract-metrics:
	@mkdir -p $(DOCS_DIR)
	cd $(PROJECT_DIR) && $(PYTHON) $(SCRIPTS_DIR)/extract_metrics.py --base-dir . --output docs/metrics_summary.json

update-metrics-table:
	$(PYTHON) $(SCRIPTS_DIR)/update_metrics_table.py \
		--input $(PROJECT_DIR)/docs/metrics_summary.json \
		--output $(METRICS_TABLE_MD)

metrics: extract-metrics update-metrics-table
	@echo "[OK] Metrics updated: $(METRICS_TABLE_MD) and $(DOCS_DIR)/metrics_summary.json"

hardware-pipeline: check-system benchmark-all profile-migraphx-all metrics
	@echo "[OK] Hardware pipeline complete — review $(METRICS_TABLE_MD) and $(DOCS_DIR)/"

# ============================================================================
# Cleanup
# ============================================================================
.PHONY: clean clean-all

clean:
	rm -rf $(OUTPUT_DIR)
	rm -f benchmark_results.json *.json
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "[OK] Clean"

clean-all: clean
	rm -rf $(VENV_PATH)
	@echo "[OK] Clean all"
