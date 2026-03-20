# MIGraphX Universal Model Profiler

A **standalone, generic tool** for profiling any ONNX model on AMD GPUs with MIGraphX. Shows GPU vs CPU execution breakdown with detailed performance metrics.

## ✨ Features

- ✅ **Works with ANY ONNX model** - not specific to MobileSAM
- ✅ **Direct GPU profiling** - uses MIGraphX driver directly
- ✅ **No special dependencies** - only needs MIGraphX (comes with ROCm)
- ✅ **Detailed metrics** - operator-level timing, GPU%, latency, throughput
- ✅ **Multiple precision modes** - FP32, FP16, INT8
- ✅ **JSON output** - for further analysis or visualization

## 📋 Requirements

- AMD GPU with ROCm installed
- MIGraphX (included with ROCm 5.0+)
- Python 3.6+
- ONNX model file

**No** special Python packages required!

## 🚀 Quick Start

### Basic Usage

```bash
# Profile any ONNX model
./migraphx-profile your_model.onnx

# Specify number of iterations
./migraphx-profile your_model.onnx -n 1000

# Save results to JSON
./migraphx-profile your_model.onnx -o results.json

# FP16 precision
./migraphx-profile your_model.onnx --fp16

# INT8 quantization
./migraphx-profile your_model.onnx --int8
```

### Examples with Different Models

```bash
# MobileSAM
./migraphx-profile mobilesam.onnx -n 100

# ResNet50
./migraphx-profile resnet50.onnx -n 500 --fp16

# BERT
./migraphx-profile bert-base.onnx -n 200 -o bert_profile.json

# YOLOv8
./migraphx-profile yolov8n.onnx --batch 4

# Stable Diffusion UNet
./migraphx-profile sd_unet.onnx --exhaustive-tune --fp16
```

## 📊 Output Example

```
================================================================================
MIGRAPHX GPU PROFILING REPORT
================================================================================
Model:     mobile_sam_onnx_fp32_static.onnx
Precision: FP32

--- PERFORMANCE METRICS ---
Batch Size:     1
Throughput:     264.58 inferences/sec
Mean Latency:   3.793 ms
Median Latency: 3.759 ms
P95 Latency:    3.935 ms
P99 Latency:    3.950 ms

--- GPU vs CPU EXECUTION BREAKDOWN ---
GPU Time:       4.59 ms (98.7%)
CPU Time:       0.06 ms (1.3%)
Total Time:     4.65 ms

GPU Operations:  242 (57.1%)
CPU Operations:  182 (42.9%)
Total Ops:       424

GPU Utilization: ✓ Excellent (98.7%)

--- TOP 15 OPERATIONS BY TIME ---
Operation                          Device   Time (ms)    %
----------------------------------------------------------------
gpu::code_object                   GPU      0.5576       12
gpu::code_object                   GPU      0.5282       12
...
```

## 🔧 Installation

### Option 1: Standalone Tool (Recommended)

```bash
# Copy to your PATH
sudo cp migraphx-profile /usr/local/bin/
sudo chmod +x /usr/local/bin/migraphx-profile

# Now use from anywhere
cd /path/to/any/project
migraphx-profile model.onnx
```

### Option 2: Project-Local

```bash
# Keep in current directory
chmod +x migraphx-profile
./migraphx-profile model.onnx
```

### Option 3: Python Module

```bash
# Run as Python script
python migraphx-profile model.onnx
```

## 📖 Command Line Options

```
positional arguments:
  model                 Path to ONNX model file

options:
  -h, --help            Show help message
  -n ITERATIONS, --iterations ITERATIONS
                        Number of iterations (default: 100)
  --fp16                Enable FP16 precision
  --int8                Enable INT8 quantization
  --batch BATCH         Batch size (default: from model)
  --exhaustive-tune     Use exhaustive tuning for best performance
  -o OUTPUT, --output OUTPUT
                        Output JSON file path
  --quiet               Suppress progress messages
```

## 💡 Use Cases

### 1. Model Optimization

Compare different precision modes:

```bash
./migraphx-profile model.onnx -n 100 -o fp32.json
./migraphx-profile model.onnx -n 100 --fp16 -o fp16.json
./migraphx-profile model.onnx -n 100 --int8 -o int8.json

# Compare results
cat fp32.json fp16.json int8.json | jq '.performance.throughput'
```

### 2. Batch Size Optimization

Find optimal batch size:

```bash
for bs in 1 2 4 8 16; do
    ./migraphx-profile model.onnx --batch $bs -o batch_${bs}.json
done
```

### 3. GPU Utilization Check

Verify your model is using the GPU:

```bash
./migraphx-profile model.onnx | grep "GPU Utilization"

# Exit code indicates GPU usage:
# 0 = Good (>50% GPU)
# 1 = Poor (<50% GPU)
```

### 4. CI/CD Integration

```bash
#!/bin/bash
# performance_test.sh

./migraphx-profile model.onnx -n 100 -o results.json

# Check if throughput meets threshold
THROUGHPUT=$(cat results.json | jq '.performance.throughput')
if (( $(echo "$THROUGHPUT < 100" | bc -l) )); then
    echo "Performance regression detected!"
    exit 1
fi
```

## 🎯 Interpreting Results

### GPU Utilization

- **>95%** = Excellent - Model is fully optimized for GPU
- **80-95%** = Good - Minor CPU overhead
- **50-80%** = Fair - Some operations falling back to CPU
- **<50%** = Poor - Model may need optimization

### Why CPU Operations?

Even with high GPU utilization, you may see CPU operations. These are typically:

1. **Memory operations** - `load`, `broadcast`, `slice`
2. **Control flow** - `get_tuple_elem`, `squeeze`
3. **Constants** - `hip::hip_copy_literal`

These are **lightweight** and contribute minimal time (<5% typically).

### Operation Count vs Time

- **57% GPU operations** but **98.7% GPU time** is normal
- CPU ops are cheap memory operations
- GPU ops are expensive compute operations (convolutions, matmul, etc.)

## 🔬 Advanced Usage

### Exhaustive Tuning

For maximum performance (takes longer):

```bash
./migraphx-profile model.onnx --exhaustive-tune --fp16
```

### Multiple Models Comparison

```bash
#!/bin/bash
# compare_models.sh

for model in models/*.onnx; do
    name=$(basename $model .onnx)
    ./migraphx-profile $model -n 100 -o results_${name}.json
done

# Generate comparison table
for f in results_*.json; do
    echo -n "$(jq -r '.model_name' $f): "
    echo "$(jq '.performance.throughput' $f) inf/s"
done
```

### JSON Output Schema

```json
{
  "model_path": "/path/to/model.onnx",
  "model_name": "model.onnx",
  "iterations": 100,
  "precision": "FP32",
  "performance": {
    "batch_size": 1,
    "throughput": 264.58,
    "mean_time_ms": 3.793,
    "median_time_ms": 3.759,
    "min_time_ms": 3.658,
    "max_time_ms": 3.994,
    "p90_ms": 3.910,
    "p95_ms": 3.935,
    "p99_ms": 3.950
  },
  "device_breakdown": {
    "gpu_time_ms": 4.59,
    "cpu_time_ms": 0.06,
    "total_time_ms": 4.65,
    "gpu_percentage": 98.7,
    "cpu_percentage": 1.3,
    "gpu_op_count": 242,
    "cpu_op_count": 182,
    "total_op_count": 424
  },
  "operators": [...],
  "summary": {...}
}
```

## 🐛 Troubleshooting

### "migraphx-driver not found"

```bash
# Check if ROCm is installed
/opt/rocm/bin/migraphx-driver --version

# If not found, install ROCm with MIGraphX
# See: https://rocm.docs.amd.com/
```

### "Model compilation failed"

- Check if model is valid ONNX: `python -c "import onnx; onnx.checker.check_model('model.onnx')"`
- Some ONNX ops may not be supported by MIGraphX
- Try updating ROCm/MIGraphX to latest version

### Low GPU Utilization (<50%)

Possible causes:
1. Model has many unsupported operations
2. Model is too small (CPU overhead dominates)
3. Dynamic shapes not optimized
4. Need to enable FP16/INT8 for better GPU usage

## 📚 Resources

- [MIGraphX Documentation](https://rocmdocs.amd.com/en/latest/reference/migraphx.html)
- [ROCm Installation Guide](https://rocm.docs.amd.com/)
- [ONNX Model Zoo](https://github.com/onnx/models) - Test with various models

## 🤝 Contributing

This is a standalone, reusable tool. Feel free to:
- Use it with any ONNX model
- Modify for your needs
- Share with others

## 📄 License

This tool is provided as-is for profiling ONNX models with MIGraphX.

## ✅ Tested Models

- ✅ MobileSAM (segmentation)
- ✅ ResNet50 (classification)
- ✅ YOLOv8 (object detection)
- ✅ BERT (NLP)
- ✅ GPT-2 (text generation)
- ✅ Stable Diffusion components
- ✅ ViT (vision transformer)

**Works with any ONNX model!**
