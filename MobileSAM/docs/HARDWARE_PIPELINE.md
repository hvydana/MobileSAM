# New hardware bring-up: PyTorch → ONNX → benchmark → profile → metrics

Use this checklist when porting MobileSAM to a new AMD GPU / ROCm stack and regenerating **`METRICS_TABLE.md`** (repo root) and **`docs/metrics_summary.json`**.

## 1. Environment

```bash
cd MobileSAM
make setup
make check-system          # ROCm / MIGraphX / GPU
make test && make test-quick
```

Install a ROCm build of ONNX Runtime with **MIGraphXExecutionProvider** if you need GPU EP benchmarks (see `GPU_SETUP.md`).

## 2. Weights → ONNX

1. **Weights:** `make export-onnx-static` runs **`make download-weights`** first if needed and fetches **`mobile_sam.pt`** (~40 MB) from the [upstream MobileSAM](https://github.com/ChaoningZhang/MobileSAM) GitHub tree into **`MobileSAM/weights/`**. You can also run **`make download-weights`** alone, or set **`MOBILESAM_CHECKPOINT=/path/to/mobile_sam.pt`** to skip the download.
2. Export (static ONNX is required for MIGraphX `perf` and for `make benchmark` / `make profile` defaults):

```bash
make export-onnx-static    # models/mobile_sam_onnx_fp32_static.onnx
# optional: make export-onnx   # dynamic graph
```

3. For the HTTP API, copy or symlink decoder/encoder ONNX names expected by `app/config.py` (`models/`), or set **`SAM_MODEL_DIR`**.

## 3. ONNX → benchmarking (ONNXRuntime + MIGraphX EP)

Runs **`scripts/benchmark.py`** and appends **`benchmark_results.json`** in the `MobileSAM/` directory (one file, all precisions).

```bash
make benchmark-all         # fp32, fp16, bf16, int8
```

## 4. Benchmarking → profiling (MIGraphX direct)

Writes JSON under **`docs/`** for **`extract_metrics.py`**:

```bash
make profile-migraphx-all  # fp32, fp16, int8 -> docs/migraphx_profile_*.json
```

Optional: **`make profile`** for ONNXRuntime-oriented device profiling scripts.

## 5. Profiling → metrics table

Aggregates **`benchmark_results.json`**, **`docs/migraphx_profile_*.json`**, and **`rocminfo`** into **`docs/metrics_summary.json`**, then regenerates the repo-root **`METRICS_TABLE.md`**:

```bash
make metrics
```

Details: **`METRICS_README.md`** in this folder.

## 6. Accuracy (optional)

With SA-1B subset at **`../dataset/sa1b_1-10`**:

```bash
make evaluate-static       # uses static ONNX
# or: make evaluate
```

## 7. One-shot stack on new hardware

After ONNX exists under **`models/`**:

```bash
make hardware-pipeline
```

This runs **`check-system`**, **`benchmark-all`**, **`profile-migraphx-all`**, and **`metrics`**. It does **not** run export (weights may be missing) or evaluation (dataset may be missing).

## KPI targets (MobileSAM row)

| KPI | Target | Source |
|-----|--------|--------|
| Primary throughput | ≥ 240 fps (mask decoder / static export) | `METRICS_TABLE.md` |
| GPU time share | > 95% on MIGraphX direct profile | `docs/migraphx_profile_fp32.json` |

Adjust **`--target-fps`** on **`extract_metrics.py`** if your program target differs.
