# MobileSAM Device Profiling Results

## Summary

This document shows the GPU vs CPU workload distribution for MobileSAM inference on AMD hardware.

## Results with MIGraphX Driver (FP32)

**Execution Provider:** MIGraphXExecutionProvider (Direct GPU execution)

### Performance Metrics
- **Throughput:** 254.71 inferences/sec
- **Mean Latency:** 3.93 ms
- **Median Latency:** 3.92 ms
- **P95 Latency:** 4.03 ms

### Device Workload Distribution

| Metric | GPU | CPU | Total |
|--------|-----|-----|-------|
| **Execution Time** | 4.69 ms (98.7%) | 0.06 ms (1.3%) | 4.75 ms |
| **Operation Count** | 242 (57.1%) | 182 (42.9%) | 424 |

### Key Findings

✅ **Excellent GPU Utilization**
- 98.7% of execution time on GPU
- Only 1.3% overhead from CPU operations (mostly memory management)

✅ **High Performance**
- 254.71 inferences/sec throughput
- ~3.93ms average latency
- Meets expected performance targets

### CPU Operations Breakdown

The 42.9% of operations running on CPU are primarily:
- **Memory operations:** `load`, `broadcast`, `slice` (data movement)
- **Control flow:** `get_tuple_elem`, `reshape_lazy` (graph management)
- **Constants:** `hip::hip_copy_literal` (literal copying)

These operations are *lightweight* and contribute only 1.3% to total execution time.

### GPU Operations Breakdown

GPU operations account for 98.7% of execution time and include:
- **Convolutions:** Image processing and feature extraction
- **Matrix multiplications:** Attention mechanisms and linear layers
- **Element-wise operations:** Activations (GELU), normalization
- **Reductions:** Pooling and aggregation operations

## How to Run These Tests

### Quick Test (MIGraphX - Recommended)
```bash
# Direct GPU profiling using MIGraphX driver
make profile-migraphx

# Different precision modes
make profile-migraphx-fp16
make profile-migraphx-int8
```

### Alternative Method (ONNXRuntime)
```bash
# Requires onnxruntime-rocm installation
make profile-device

# All precision modes
make profile-device-all
```

## Interpreting Results

### What "GPU %" Means

- **Execution Time %:** Percentage of total inference time spent on GPU
  - Target: >90% for good GPU utilization
  - Result: **98.7%** ✅ Excellent

- **Operation Count %:** Percentage of operations executed on GPU
  - This can be lower because many CPU ops are lightweight
  - CPU ops like `load` and `broadcast` are fast memory operations
  - Result: 57.1% of operations, but only 1.3% of time ✅ Good

### Performance Comparison

| Mode | Device | Throughput | Latency | GPU Time % |
|------|--------|------------|---------|------------|
| **MIGraphX (GPU)** | AMD iGPU | ~255 inf/s | ~3.9 ms | 98.7% |
| **CPU Only** | x86 CPU | ~48 inf/s | ~21 ms | 0% |

**Speedup:** ~5.3x faster with GPU acceleration

## Bottleneck Analysis

### Not Bottlenecks
- ✅ GPU execution (98.7% of time, fully utilized)
- ✅ Model compilation (done once, cached)
- ✅ Memory transfers (minimal overhead)

### Potential Bottlenecks
- ⚠️ **CPU overhead (1.3%):** Negligible but could be further reduced with:
  - Graph optimization
  - Fused operations
  - Reduced memory copies

## Recommendations

1. **Current setup is optimal** - 98.7% GPU utilization is excellent
2. **Use MIGraphX for production** - Direct GPU execution, no ONNXRuntime overhead
3. **FP16 mode** may provide additional speedup with minimal accuracy loss
4. **INT8 quantization** for maximum throughput if accuracy requirements allow

## Files Generated

After running profiling tests, you'll find:

- `migraphx_profile_fp32.json` - Detailed FP32 profiling data
- `migraphx_profile_fp16.json` - FP16 profiling data (if run)
- `migraphx_profile_int8.json` - INT8 profiling data (if run)
- `device_profiling_*.json` - ONNXRuntime profiling (if run)

## Technical Details

### Environment
- **GPU:** AMD integrated GPU (iGPU)
- **ROCm Version:** 7.2.0
- **MIGraphX Version:** 2.15.0
- **Model:** MobileSAM (static shape ONNX)
- **Batch Size:** 1
- **Input Size:** 1024x1024

### Profiling Method
- Uses `migraphx-driver perf` for direct GPU benchmarking
- 100 iterations for statistical significance
- Measures both compilation and execution time
- Operator-level timing granularity
