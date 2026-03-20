# MobileSAM Benchmark Report

**Date:** 2026-03-19
**Author:** Automated Benchmark Pipeline

---

## System Configuration

| Component | Version/Details |
|-----------|-----------------|
| **GPU** | AMD Radeon 8050S (gfx1151) |
| **CPU** | AMD RYZEN AI MAX PRO 385 |
| **OS** | Ubuntu 24.04 (Linux 6.18.4-5-amd) |
| **ROCm** | 7.2.0 |
| **MIGraphX** | 2.15.0 |

---

## Model Export

Two ONNX models were exported from the MobileSAM PyTorch checkpoint:

| Model | Description | File Size |
|-------|-------------|-----------|
| **Dynamic ONNX** | Standard export with dynamic `orig_im_size` input | 16.4 MB |
| **Static ONNX** | Hardcoded `orig_im_size=[1500, 2250]` for MIGraphX compatibility | 16.4 MB |

**Note:** The static model is required for MIGraphX-driver benchmarking as MIGraphX does not support dynamic shapes. This introduces a ~0.16 mIoU accuracy drop.

---

## Evaluation Results

Evaluation performed on SA-1B dataset subset (10 images).

### Dynamic ONNX Model

| Image | mIoU |
|-------|------|
| sa_1.jpg | 0.624 |
| sa_2.jpg | 0.670 |
| sa_3.jpg | 0.543 |
| sa_4.jpg | 0.549 |
| sa_5.jpg | 0.688 |
| sa_6.jpg | 0.483 |
| sa_7.jpg | 0.509 |
| sa_8.jpg | 0.519 |
| sa_9.jpg | 0.512 |
| sa_10.jpg | 0.606 |
| **Overall** | **0.570** |

### Static ONNX Model

| Image | mIoU |
|-------|------|
| sa_1.jpg | 0.011 |
| sa_2.jpg | 0.670 |
| sa_3.jpg | 0.539 |
| sa_4.jpg | 0.549 |
| sa_5.jpg | 0.688 |
| sa_6.jpg | 0.456 |
| sa_7.jpg | 0.014 |
| sa_8.jpg | 0.519 |
| sa_9.jpg | 0.512 |
| sa_10.jpg | 0.211 |
| **Overall** | **0.417** |

### Evaluation Summary

| Model Type | Observed mIoU | Expected mIoU | Status |
|------------|---------------|---------------|--------|
| Dynamic ONNX | 0.570 | ~0.57 | PASS |
| Static ONNX | 0.417 | ~0.41 | PASS |

---

## Benchmark Results

### MIGraphX-driver Performance (100 iterations)

Benchmarks performed using static ONNX model with `migraphx-driver perf`.

| Precision | Throughput (inf/s) | Latency (ms) | Min (ms) | Max (ms) | Median (ms) |
|-----------|-------------------|--------------|----------|----------|-------------|
| **fp16** | 489.54 | 2.04 | 1.99 | 2.14 | 2.04 |
| **bf16** | 430.28 | 2.32 | 2.24 | 2.45 | 2.33 |
| **int8** | 315.39 | 3.17 | 3.08 | 3.42 | 3.15 |
| **fp32** | 262.77 | 3.81 | 3.66 | 53.98 | 3.82 |

### Comparison with Reference Results

Reference results from README (Strix Halo - Radeon 8060S):

| Precision | This System (8050S) | Reference (8060S) | Difference |
|-----------|---------------------|-------------------|------------|
| int8 | 315.39 inf/s | 360.37 inf/s | -12.5% |
| fp16 | 489.54 inf/s | 569.42 inf/s | -14.0% |
| bf16 | 430.28 inf/s | 537.52 inf/s | -19.9% |
| fp32 | 262.77 inf/s | 313.95 inf/s | -16.3% |

**Analysis:** The ~15-20% lower throughput is expected due to hardware differences between the AMD Radeon 8050S and the reference Radeon 8060S.

---

## Performance Ranking

Best to worst performance by precision:

1. **fp16** - 489.54 inf/s (2.04ms latency) - Best overall performance
2. **bf16** - 430.28 inf/s (2.32ms latency) - Good balance
3. **int8** - 315.39 inf/s (3.17ms latency) - Lower than expected
4. **fp32** - 262.77 inf/s (3.81ms latency) - Baseline

---

## Conclusion

- All evaluation metrics match expected values from the reference documentation
- MIGraphX-driver benchmarks complete successfully on local ROCm installation
- fp16 precision provides the best throughput/latency trade-off
- Hardware differences account for the ~15-20% performance gap vs reference

---

## Reproduction

To reproduce these results:

```bash
cd /home/amd/Work/sprint-4/MobileSAM/MobileSAM

# Check system requirements
make check-system

# Full pipeline
make all

# Or individual steps:
make setup
make export-onnx
make export-onnx-static
make evaluate
make evaluate-static
make benchmark-migraphx-driver
```
