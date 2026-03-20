# MobileSAM API Dockerfile
# Supports ROCm/MIGraphX acceleration when available

# Base image with ROCm support
FROM rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV MODEL_DIR=/app/models
ENV SAM_CHECKPOINT=/app/MobileSAM/weights/mobile_sam.pt
ENV ONNX_MODEL_PATH=/app/models/mobile_sam_onnx_fp32.onnx

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for layer caching
COPY api/requirements.txt /app/api/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r /app/api/requirements.txt

# Try to install MIGraphX ONNX Runtime (may not be available in all environments)
RUN pip install --no-cache-dir onnxruntime-rocm || \
    pip install --no-cache-dir onnxruntime-migraphx || \
    echo "Using default onnxruntime"

# Clone MobileSAM repository
RUN git clone https://github.com/ChaoningZhang/MobileSAM.git /app/MobileSAM && \
    cd /app/MobileSAM && pip install -e .

# Create model directory
RUN mkdir -p /app/models

# Copy application code
COPY api/ /app/api/
COPY onnx_export.py /app/
COPY onnx_export_static.py /app/
COPY Model_Evaluation/ /app/Model_Evaluation/

# Copy dataset for evaluation (optional - can mount at runtime)
COPY --chown=root:root . /app/src/

# Download MobileSAM weights if not present
RUN if [ ! -f /app/MobileSAM/weights/mobile_sam.pt ]; then \
    mkdir -p /app/MobileSAM/weights && \
    wget -q https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt \
    -O /app/MobileSAM/weights/mobile_sam.pt; \
    fi

# Export ONNX model
RUN cd /app/MobileSAM && python /app/onnx_export.py && \
    mv mobile_sam_onnx_fp32.onnx /app/models/

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
