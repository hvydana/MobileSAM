# MobileSAM FastAPI service

ONNX-based MobileSAM with a FastAPI API, ROCm/MIGraphX-oriented tooling, and a single pinned `requirements.txt`.

## Layout

| Path | Purpose |
|------|---------|
| `MobileSAM/app/` | FastAPI app (`main`, routes, services) |
| `MobileSAM/models/` | ONNX models (`SAM_MODEL_DIR` / `models/`) |
| `MobileSAM/scripts/` | Export, benchmark, evaluation, profiling, metrics |
| `MobileSAM/docs/` | Hardware pipeline, profiling notes, generated metrics JSON |
| `MobileSAM/tests/` | Pytest (`test_imports`, `test_api`) |
| `MobileSAM/src/MobileSAM/` | Upstream MobileSAM package (editable install) |
| `METRICS_TABLE.md` | Performance KPI table for this model (regenerated via `make metrics`) |
| `venv/` | Virtualenv (`make setup` → `../venv`) |

## Quick start

```bash
cd MobileSAM
make setup
make test
```

## New hardware: full pipeline (PyTorch → ONNX → benchmark → profile → metrics)

Step-by-step: **[MobileSAM/docs/HARDWARE_PIPELINE.md](MobileSAM/docs/HARDWARE_PIPELINE.md)**

One command after ONNX files exist under `models/`:

```bash
cd MobileSAM
make hardware-pipeline    # check-system + benchmark-all + profile-migraphx-all + metrics
```

Regenerate **`METRICS_TABLE.md`** (repo root) after benchmarks/profiling:

```bash
cd MobileSAM
make metrics
```

## ONNX export

Save **`mobile_sam.pt`** as **`MobileSAM/weights/mobile_sam.pt`** (export scripts resolve paths from the project root). Override with **`MOBILESAM_CHECKPOINT`** if the file lives elsewhere. ONNX is written under **`MobileSAM/models/`**.

```bash
cd MobileSAM
make export-onnx-static
```

## Run API

```bash
cd MobileSAM
make run
```

## Documentation

| Doc | Content |
|-----|---------|
| [docs/HARDWARE_PIPELINE.md](MobileSAM/docs/HARDWARE_PIPELINE.md) | Bring-up order and targets |
| [docs/METRICS_README.md](MobileSAM/docs/METRICS_README.md) | Metrics extraction and `make metrics` |
| [METRICS_TABLE.md](METRICS_TABLE.md) | MobileSAM KPI table |
| [docs/GPU_SETUP.md](MobileSAM/docs/GPU_SETUP.md) | ROCm / ONNX Runtime EP |
| [docs/Readme.md](MobileSAM/docs/Readme.md) | Original export / benchmark notes |

Other root files: `MODEL_REFERENCE.md`, `QUICK_REFERENCE.md`, `PROFILING_TOOLS_SUMMARY.md`, `MIGRAPHX_PROFILER_README.md`.

## Makefile

```bash
cd MobileSAM
make help
```
