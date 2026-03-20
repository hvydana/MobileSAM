# GPU Acceleration Setup for MobileSAM

This guide explains how to enable GPU acceleration for MobileSAM profiling and benchmarking.

## Current Status

Run the provider check to see what's currently available:

```bash
python tests/check_providers.py
```

## Requirement: ONNXRuntime with MIGraphX Support

The current ONNXRuntime installation (`onnxruntime` package) only supports CPU execution. To enable AMD GPU acceleration with MIGraphX, you need a special build of ONNXRuntime with the MIGraphX Execution Provider.

### Option 1: Install Pre-built ROCm ONNXRuntime (Recommended)

AMD provides ROCm-enabled ONNXRuntime wheels for specific ROCm versions:

1. **Check your ROCm version:**
   ```bash
   cat /opt/rocm/.info/version
   ```

2. **Uninstall current ONNXRuntime:**
   ```bash
   pip uninstall onnxruntime
   ```

3. **Install ROCm ONNXRuntime:**

   For ROCm 6.0+:
   ```bash
   # Check the latest version at https://pypi.org/project/onnxruntime-rocm/
   pip install onnxruntime-rocm
   ```

   Or try installing from AMD's ROCm repository:
   ```bash
   pip install onnxruntime-rocm --extra-index-url https://download.onnxruntime.ai
   ```

4. **Verify installation:**
   ```bash
   python tests/check_providers.py
   ```

   You should now see `MIGraphXExecutionProvider` or `ROCMExecutionProvider` in the list.

### Option 2: Build ONNXRuntime from Source with MIGraphX

If pre-built wheels are not available for your ROCm version, you can build from source:

1. **Prerequisites:**
   ```bash
   # Install build dependencies
   sudo apt-get update
   sudo apt-get install -y \
       build-essential \
       cmake \
       git \
       python3-dev \
       python3-pip \
       libprotobuf-dev \
       protobuf-compiler
   ```

2. **Install MIGraphX:**
   ```bash
   # MIGraphX should be installed with your ROCm installation
   # Verify it's available:
   /opt/rocm/bin/migraphx-driver --version
   ```

3. **Clone and build ONNXRuntime:**
   ```bash
   git clone --recursive https://github.com/Microsoft/onnxruntime
   cd onnxruntime

   # Build with MIGraphX execution provider
   ./build.sh \
       --config Release \
       --build_wheel \
       --use_migraphx \
       --migraphx_home /opt/rocm \
       --cmake_extra_defines CMAKE_HIP_COMPILER=/opt/rocm/bin/hipcc \
       --parallel
   ```

4. **Install the built wheel:**
   ```bash
   pip install build/Linux/Release/dist/onnxruntime_gpu-*.whl
   ```

### Option 3: Use Docker with ROCm Support

The easiest way is to use the provided Docker container which has everything pre-configured:

```bash
# Build the ROCm Docker image
make docker-build-rocm

# Run tests inside Docker
make docker-run-rocm
docker exec mobilesam-api-rocm python tests/check_providers.py
```

## Verifying GPU Acceleration

After installing ROCm-enabled ONNXRuntime, verify it works:

```bash
# Check available providers
python tests/check_providers.py

# Run a quick profiling test
python tests/test_device_profiling.py \
    --model models/mobile_sam_onnx_fp32_static.onnx \
    -n 10 \
    -o test_gpu.json
```

If MIGraphX is working, you should see output like:

```
Available execution providers: ['MIGraphXExecutionProvider', 'CPUExecutionProvider']
Using MIGraphXExecutionProvider for AMD GPU acceleration
Session created with providers: ['MIGraphXExecutionProvider']

--- DEVICE BREAKDOWN ---
GPU Time:            X.XX ms (XX.X%)
CPU Time:            X.XX ms (XX.X%)
```

## Common Issues

### Issue: MIGraphXExecutionProvider not available

**Causes:**
- ONNXRuntime not built with MIGraphX support
- ROCm/MIGraphX not properly installed
- Incompatible ROCm version

**Solution:**
1. Verify ROCm is installed: `rocminfo`
2. Verify MIGraphX is installed: `/opt/rocm/bin/migraphx-driver --version`
3. Reinstall onnxruntime-rocm or build from source

### Issue: Session falls back to CPUExecutionProvider

**Causes:**
- GPU not detected
- Permissions issues accessing GPU devices
- Model contains unsupported operations

**Solution:**
1. Check GPU is detected: `rocm-smi`
2. Verify user is in `video` and `render` groups:
   ```bash
   sudo usermod -a -G video,render $USER
   # Logout and login again
   ```
3. Check MIGraphX logs for unsupported ops (set `MIGRAPHX_TRACE_MLIR=1`)

### Issue: Low GPU utilization

Even with MIGraphX enabled, some operations may run on CPU if:
- The operation is not supported by MIGraphX
- The operation is too small to benefit from GPU acceleration
- Memory transfer overhead outweighs GPU computation benefits

Use the profiling tool to see which operations run where:
```bash
make profile-device-all
```

## Environment Variables

Useful environment variables for debugging:

```bash
# Enable MIGraphX operator dumping
export ORT_MIGRAPHX_DUMP_MODEL_OPS=1

# Enable MIGraphX tracing
export MIGRAPHX_TRACE_MLIR=1

# Enable ONNXRuntime logging
export ORT_LOG_SEVERITY_LEVEL=1
```

## Performance Expectations

With proper GPU acceleration, you should see:

| Precision | Expected Throughput | Expected Latency |
|-----------|---------------------|------------------|
| FP32      | ~270 inf/s          | ~3.7 ms          |
| FP16      | ~460 inf/s          | ~2.2 ms          |
| BF16      | ~440 inf/s          | ~2.3 ms          |
| INT8      | ~280 inf/s          | ~3.6 ms          |

CPU-only performance is typically:
- Throughput: ~30-50 inf/s
- Latency: ~20-30 ms

## Next Steps

Once GPU acceleration is working:

1. Run full profiling benchmarks:
   ```bash
   make profile-device-all
   ```

2. Compare performance across precision modes:
   ```bash
   cat device_profiling_comparison.json
   ```

3. Analyze operator-level device placement:
   ```bash
   cat device_profiling_fp32.json | jq '.profiling_statistics.operator_breakdown'
   ```
