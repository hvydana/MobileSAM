# MobileSAM Performance Metrics Table

## Benchmark Results Summary

| Model | Arch | Status | Primary KPI | Target | Secondary | Peak Mem | Dtype | Note |
|-------|------|--------|-------------|--------|-----------|----------|-------|------|
| MobileSAM | ViT | PASS | 271.9 fps | 240.0 fps | p50=3.68ms | 316 MB | float32 | mask decoder only - MIGraphX Direct FP32 |

---

## Detailed Metrics Tracking

### Performance Metrics

| Metric | Value | Unit | Target | Status | Notes |
|--------|-------|------|--------|--------|-------|
| **Throughput (FPS)** | 271.9 | fps | 240.0 | ✅ 113% of target | Mask decoder only |
| **Latency (p50)** | 3.68 | ms | 4.17 ms | ✅ 12% below target | Median inference time |
| **Peak Memory** | 316 | MB | - | ✅ | GPU memory usage |
| **GPU Utilization** | 98.7 | % | >95 | ✅ | Hardware efficiency |
| **Data Type** | float32 | - | - | ✅ | Full precision |

### MIGraphX Direct Benchmarks

| Precision | Throughput (inf/s) | Latency (ms) | GPU Utilization (%) | Status |
|-----------|-------------------|--------------|---------------------|--------|
| **FP32** | 271.85 | 3.68 | 98.7 | ✅ Excellent |
| **FP16** | 497.68 | 2.01 | 97.9 | ✅ Excellent |
| **BF16** | ~440 (expected) | ~2.3 (expected) | >95 (expected) | ⏳ To be measured |
| **INT8** | 331.58 | 3.02 | 98.4 | ✅ Excellent |

### ONNXRuntime Benchmarks (Current - Not Optimal)

| Precision | Throughput (inf/s) | Latency (ms) | Status |
|-----------|-------------------|--------------|--------|
| FP32 | 56.63 | 17.66 | ❌ 4.8x slower than direct MIGraphX |
| FP16 | 58.17 | 17.19 | ❌ 8.6x slower than direct MIGraphX |
| BF16 | 56.88 | 17.58 | ⚠️ GPU acceleration unclear |
| INT8 | 59.51 | 16.80 | ❌ 5.6x slower than direct MIGraphX |

> **Note:** ONNXRuntime results indicate GPU acceleration is not working properly. Use MIGraphX direct benchmarks for accurate performance.

---

## System Information

| Component | Value |
|-----------|-------|
| **GPU** | AMD RYZEN AI MAX PRO 385 w/ Radeon 8050S |
| **ROCm Version** | 7.2.0 |
| **Date** | 2026-03-21 19:47 |

---

## Performance Analysis

### Strengths
- ✅ **Excellent GPU utilization:** 98.7% when using MIGraphX directly
- ✅ **Good FPS:** 271.9 fps for ViT-based segmentation
- ✅ **Low latency:** 3.68ms enables real-time applications
- ✅ **Moderate memory:** Reasonable for segmentation model

### Areas for Improvement
- ✅ **Target achieved**
- ⚠️ **Optimization potential:** FP16/INT8 quantization could improve throughput
- ⚠️ **Full pipeline:** Current benchmark excludes set_image (encoder)

### Recommendations
1. **Test FP16 mode** - Expected ~2x speedup
2. **Test INT8 mode** - Possible additional speedup with minimal accuracy loss
3. **Benchmark full pipeline** - Include encoder for E2E metrics
4. **Use MIGraphX directly** - Avoid ONNXRuntime overhead for production

---

## Metrics Tracking Template

Use this table to track performance across updates:

| Date | Version | FPS | Latency (ms) | Peak Mem (MB) | GPU % | Precision | Notes |
|------|---------|-----|--------------|---------------|-------|-----------|-------|
| 2026-03-21 | latest | 271.9 | 3.68 | 316 | 98.7 | FP32 | MIGraphX Direct FP32 |

---

## Conversion Formulas

```
FPS to Latency (ms):
Latency = 1000 / FPS
Example: 1000 / 271.9 = 3.68 ms

Throughput (inf/s) to FPS:
FPS = Throughput (assuming 1 inference = 1 frame)
Example: 271.85 inf/s ≈ 271.85 fps

Latency (ms) to Throughput (inf/s):
Throughput = 1000 / Latency
Example: 1000 / 3.68 = 272.09 inf/s
```

---

## Status Legend

| Symbol | Meaning |
|--------|---------|
| ✅ | Pass / Good performance |
| ⚠️ | Warning / Below target but acceptable |
| ❌ | Fail / Significant performance issue |
| ⏳ | Pending / To be measured |
| 🔄 | In progress / Being optimized |

---

*Auto-generated from metrics_summary.json*
*Last Updated: 2026-03-21 19:47:14*
