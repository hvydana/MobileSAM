# Model Performance Reference Table

Auto-generated from regression report for AMD RYZEN AI MAX+ 395 w/ Radeon 8060S

**Total Models**: 23
**System**: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
**ROCm**: 7.12.60700
**Date**: 2026-03-13

---

## Quick Reference: All Models

| Model | Arch | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Status |
|-------|------|-----|--------|--------------|-------------|-------|--------|
| PaDiM | CNN | 618.8 | 60.0 | 1.61 | 90 | float32 | ✅ |
| GDR-Net | CNN | 601.3 | 480.0 | 1.66 | 95 | float16 | ✅ |
| 3D-UNet | 3D_CNN | 413.4 | 240.0 | 2.42 | 77 | float16 | ✅ |
| MobileNetV3 | CNN | 355.7 | 240.0 | 2.81 | 69 | float16 | ✅ |
| MobileSAM | ViT | 206.2 | 240.0 | 4.86 | 316 | float32 | ✅ |
| YOLOv12n | CNN | 162.6 | 240.0 | 6.15 | 72 | float16 | ✅ |
| DeepSort | CNN | 160.9 | 240.0 | 6.21 | 84 | float16 | ✅ |
| CLIP | VLM | 135.9 | 10.0 | 7.35 | 335 | float16 | ✅ |
| CrossFormer | ViT | 135.5 | 60.0 | 7.36 | 150 | float16 | ✅ |
| EfficientNetV2 | CNN | 121.5 | 240.0 | 8.22 | 156 | float16 | ✅ |
| ViNT | CNN+Transformer | 118.0 | 30.0 | 8.54 | 100 | float16 | ✅ |
| CenterPoint | CNN | 53.5 | 30.0 | 18.71 | 411 | float16 | ✅ |
| CenterPoint (E2E) | CNN | 33.5 | 30.0 | 29.85 | 624 | float16 | ✅ |
| RAFT-Stereo | RNN | 9.0 | 30.0 | 110.70 | 416 | float32 | ✅ |
| EasyOCR | CNN | 6.6 | 120.0 | 150.88 | 300 | float32 | ✅ |
| Janus-Pro-1B | MLLM | 1.0 | 0.0 | 966.53 | 4155 | bfloat16 | ✅ |
| Janus-Pro-7B | MLLM | 0.3 | 0.0 | 0.00 | 14534 | bfloat16 | ✅ |
| Whisper Small | Transformer | 0.0 | 0.0 | 0.00 | 571 | float16 | ✅ |
| Insanely Fast Whisper | Transformer | 0.0 | 0.0 | 0.00 | 808 | float16 | ✅ |
| XTTS-v2 | GPT+HiFiGAN | 0.0 | 0.0 | 0.00 | 2058 | float32 | ✅ |
| OpenVLA | VLA | 0.0 | 0.0 | 0.00 | 14782 | bfloat16 | ✅ |
| Pi0.5 | VLA | 0.0 | 0.0 | 0.00 | 7280 | bfloat16 | ✅ |
| cogact | VLA | 0.0 | 0.0 | 0.00 | 0 |  | ❌ |

---

## Performance Tiers

### Ultra-Fast (>500 fps)
Suitable for: Real-time critical systems, high-throughput pipelines

| Model | FPS | Latency | Use Case |
|-------|-----|---------|----------|
| PaDiM | 618.8 | 1.61ms | full PaDiM pipeline (feature extraction + Mahalano... |
| GDR-Net | 601.3 | 1.66ms | ResNet34 + pose head proxy (~21M params, real pret... |

### Fast (200-500 fps)
Suitable for: Real-time applications, video processing

| Model | FPS | Latency | Use Case |
|-------|-----|---------|----------|
| 3D-UNet | 413.4 | 2.42ms | production-sized channels (32,64,128,256) with 96^... |
| MobileNetV3 | 355.7 | 2.81ms | - |
| MobileSAM | 206.2 | 4.86ms | mask decoder only (set_image excluded from timing) |

### Medium (50-200 fps)
Suitable for: Interactive applications, moderate throughput

| Model | FPS | Latency | Use Case |
|-------|-----|---------|----------|
| YOLOv12n | 162.6 | 6.15ms | - |
| DeepSort | 160.9 | 6.21ms | YOLO det + DeepSort active |
| CLIP | 135.9 | 7.35ms | - |
| CrossFormer | 135.5 | 7.36ms | real CrossFormer-S (30.7M params, pretrained on Im... |
| EfficientNetV2 | 121.5 | 8.22ms | 240fps target calibrated for high-end NVIDIA GPUs;... |
| ViNT | 118.0 | 8.54ms | real ViNT (EfficientNet-B0 encoder + 4-layer Trans... |
| CenterPoint | 53.5 | 18.71ms | real CenterPoint backbone+neck+head (6.0M params, ... |

### Slow (<50 fps)
Suitable for: Batch processing, non-real-time applications

| Model | FPS | Latency | Use Case |
|-------|-----|---------|----------|
| CenterPoint (E2E) | 33.5 | 29.85ms | full E2E pipeline (voxelize -> PFN -> backbone -> ... |
| RAFT-Stereo | 9.0 | 110.70ms | real RAFT-Stereo (11.1M params, 12 iters, 3 GRU la... |
| EasyOCR | 6.6 | 150.88ms | full CRAFT+CRNN pipeline; 120fps target is recogni... |
| Janus-Pro-1B | 1.0 | 966.53ms | DeepSeek Janus-Pro-1B (multimodal understanding, g... |
| Janus-Pro-7B | 0.3 | 0.00ms | DeepSeek Janus-Pro-7B (multimodal understanding, g... |

---

## Models by Architecture

### 3D CNN (1 models)

| Model | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Notes |
|-------|-----|--------|--------------|-------------|-------|-------|
| 3D-UNet | 413.4 | 240.0 | 2.42 | 77 | float16 | production-sized channels (32,64,128,256) with 96^3 input |

### CNN (10 models)

| Model | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Notes |
|-------|-----|--------|--------------|-------------|-------|-------|
| PaDiM | 618.8 | 60.0 | 1.61 | 90 | float32 | full PaDiM pipeline (feature extraction + Mahalanobis scorin... |
| GDR-Net | 601.3 | 480.0 | 1.66 | 95 | float16 | ResNet34 + pose head proxy (~21M params, real pretrained bac... |
| MobileNetV3 | 355.7 | 240.0 | 2.81 | 69 | float16 | - |
| YOLOv12n | 162.6 | 240.0 | 6.15 | 72 | float16 | - |
| DeepSort | 160.9 | 240.0 | 6.21 | 84 | float16 | YOLO det + DeepSort active |
| EfficientNetV2 | 121.5 | 240.0 | 8.22 | 156 | float16 | 240fps target calibrated for high-end NVIDIA GPUs; ~120fps e... |
| ViNT | 118.0 | 30.0 | 8.54 | 100 | float16 | real ViNT (EfficientNet-B0 encoder + 4-layer Transformer, pr... |
| CenterPoint | 53.5 | 30.0 | 18.71 | 411 | float16 | real CenterPoint backbone+neck+head (6.0M params, BEV-only, ... |
| CenterPoint (E2E) | 33.5 | 30.0 | 29.85 | 624 | float16 | full E2E pipeline (voxelize -> PFN -> backbone -> neck -> he... |
| EasyOCR | 6.6 | 120.0 | 150.88 | 300 | float32 | full CRAFT+CRNN pipeline; 120fps target is recognition-only,... |

### RNN (1 models)

| Model | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Notes |
|-------|-----|--------|--------------|-------------|-------|-------|
| RAFT-Stereo | 9.0 | 30.0 | 110.70 | 416 | float32 | real RAFT-Stereo (11.1M params, 12 iters, 3 GRU layers, pret... |

### Speech/Audio (1 models)

| Model | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Notes |
|-------|-----|--------|--------------|-------------|-------|-------|
| XTTS-v2 | 0.0 | 0.0 | 0.00 | 2058 | float32 | - |

### Transformer/ViT (4 models)

| Model | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Notes |
|-------|-----|--------|--------------|-------------|-------|-------|
| MobileSAM | 206.2 | 240.0 | 4.86 | 316 | float32 | mask decoder only (set_image excluded from timing) |
| CrossFormer | 135.5 | 60.0 | 7.36 | 150 | float16 | real CrossFormer-S (30.7M params, pretrained on ImageNet-1K) |
| Whisper Small | 0.0 | 0.0 | 0.00 | 571 | float16 | - |
| Insanely Fast Whisper | 0.0 | 0.0 | 0.00 | 808 | float16 | pipeline + flash_attention_2 + batch=24 (A100 reference: RTF... |

### Vision-Language (3 models)

| Model | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Notes |
|-------|-----|--------|--------------|-------------|-------|-------|
| CLIP | 135.9 | 10.0 | 7.35 | 335 | float16 | - |
| Janus-Pro-1B | 1.0 | 0.0 | 966.53 | 4155 | bfloat16 | DeepSeek Janus-Pro-1B (multimodal understanding, generate 64... |
| Janus-Pro-7B | 0.3 | 0.0 | 0.00 | 14534 | bfloat16 | DeepSeek Janus-Pro-7B (multimodal understanding, generate 64... |

### Vision-Language-Action (3 models)

| Model | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Notes |
|-------|-----|--------|--------------|-------------|-------|-------|
| OpenVLA | 0.0 | 0.0 | 0.00 | 14782 | bfloat16 | - |
| Pi0.5 | 0.0 | 0.0 | 0.00 | 7280 | bfloat16 | - |
| cogact | 0.0 | 0.0 | 0.00 | 0 |  | - |

---

## Statistics

**Total Models**: 23

**FPS Range**: 0.3 - 618.8
**Average FPS**: 184.3
**Median FPS**: 135.5

**Memory Range**: 69 - 14,782 MB
**Average Memory**: 2,158 MB

**Data Type Distribution**:
- float16: 13 models (56.5%)
- float32: 5 models (21.7%)
- bfloat16: 4 models (17.4%)
- : 1 models (4.3%)

---

## MobileSAM Context

**MobileSAM Performance**: 206.2 fps

**Similar Performance Models** (±20% fps):

_No models with similar performance_

**Faster Models** (>206.2 fps):

| Model | FPS | Speedup | Arch |
|-------|-----|---------|------|
| PaDiM | 618.8 | 3.00x | CNN |
| GDR-Net | 601.3 | 2.92x | CNN |
| 3D-UNet | 413.4 | 2.00x | 3D_CNN |
| MobileNetV3 | 355.7 | 1.73x | CNN |

---

*Auto-generated from combined_all_backends 9.html*
