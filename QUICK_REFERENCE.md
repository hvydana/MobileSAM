# Quick Reference - GPU Profiling Tools

## ⚡ TL;DR - For Any ONNX Model

```bash
# Profile ANY ONNX model in 1 command:
./migraphx-profile your_model.onnx

# That's it! Works with MobileSAM, ResNet, BERT, YOLO, etc.
```

---

## 🚀 Common Commands

```bash
# Basic profiling
./migraphx-profile model.onnx

# More iterations for accuracy
./migraphx-profile model.onnx -n 500

# FP16 precision
./migraphx-profile model.onnx --fp16

# Save results
./migraphx-profile model.onnx -o results.json

# Compare precisions
./migraphx-profile model.onnx -o fp32.json
./migraphx-profile model.onnx --fp16 -o fp16.json
```

---

## 📊 Reading Results

```
GPU Time: 4.59 ms (98.7%)   ← Excellent! >95% is great
CPU Time: 0.06 ms (1.3%)    ← Low overhead = good

Throughput: 264.58 inf/s    ← Higher is better
Latency: 3.793 ms           ← Lower is better
```

**GPU Utilization Guide:**
- 95%+ = ✅ Excellent
- 80-95% = ✅ Good  
- 50-80% = ⚠️ Fair
- <50% = ❌ Needs optimization

---

## 🎯 Use Cases

### Test New Model
```bash
./migraphx-profile new_model.onnx -n 50
```

### Production Optimization
```bash
# Test all modes
for mode in "" "--fp16" "--int8"; do
    ./migraphx-profile model.onnx $mode -o result_${mode:-fp32}.json
done
```

### Multiple Models Comparison
```bash
for m in models/*.onnx; do
    ./migraphx-profile $m -o $(basename $m .onnx).json
done
```

---

## 🔧 Installation

```bash
# System-wide (use from anywhere)
sudo cp migraphx-profile /usr/local/bin/

# Project-local
chmod +x migraphx-profile
./migraphx-profile model.onnx
```

---

## ✅ What Makes It Generic?

- ✅ Takes any ONNX file as input
- ✅ No hardcoded paths or model names
- ✅ No model-specific assumptions
- ✅ Works with vision, NLP, audio, any domain
- ✅ Parses standard MIGraphX output format

**It's truly universal!**

---

## 🆘 Quick Troubleshooting

**"migraphx-driver not found"**
```bash
/opt/rocm/bin/migraphx-driver --version
# If missing, install ROCm
```

**Low GPU % (<50%)**
- Try `--fp16` for better GPU utilization
- Check if model has unsupported ops
- Some models just have lots of CPU-only ops

**Model compilation takes long**
- First run compiles, subsequent runs are cached
- Use `--exhaustive-tune` only when needed

---

## 📖 Full Documentation

- `MIGRAPHX_PROFILER_README.md` - Complete guide
- `PROFILING_TOOLS_SUMMARY.md` - Tool comparison
- `GPU_SETUP.md` - Advanced setup

---

## 💡 Pro Tips

1. Start with `-n 50` for quick tests
2. Use `-n 500+` for production benchmarks  
3. Save JSON for later comparison
4. FP16 often gives 2x speedup with minimal accuracy loss
5. Batch size optimization can double throughput

**Happy profiling! 🚀**
