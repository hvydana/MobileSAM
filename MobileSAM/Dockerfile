# MobileSAM API - Production Dockerfile
# Supports ROCm/MIGraphX acceleration

FROM rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV MODEL_DIR=/app/models
ENV SAM_MODEL_DIR=/app/models
ENV SAM_LOG_LEVEL=info

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git wget curl \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Try to install ROCm ONNX Runtime
RUN pip install --no-cache-dir onnxruntime-rocm || \
    pip install --no-cache-dir onnxruntime-migraphx || \
    echo "Using default onnxruntime"

# Copy application code
COPY app/ /app/app/
COPY src/ /app/src/

# Create models directory
RUN mkdir -p /app/models

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
