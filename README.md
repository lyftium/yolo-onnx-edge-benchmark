# YOLO ONNX Edge Inference & Quantization Benchmark

[![CI](https://github.com/lyftium/yolo-onnx-edge-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/lyftium/yolo-onnx-edge-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reproducible edge-deployment benchmark comparing **PyTorch CPU FP32**, **ONNX Runtime CPU FP32**, **ONNX Runtime CPU Dynamic INT8 PTQ**, and **ONNX Runtime CoreML FP32** on public **`YOLO11n`** (`2.62M` params) across standard (`640×640`) and high-rate tracker (`320×320`) input resolutions.

Instead of reporting only synthetic throughput, every run measures **artifact footprint (`MB`)**, **warmup-excluded `p50` / `p95` latency and `FPS`**, **raw head tensor cosine similarity**, and **class-aware NMS box-IoU detection parity** against the PyTorch FP32 reference.

---

## Key Empirical Findings (Apple M1 Pro, 4 CPU Threads)

Measured from [`results/edge_benchmark.json`](results/edge_benchmark.json) (`Python 3.11.3`, `torch 2.14.1`, `onnx 1.17.0`, `onnxruntime 1.31.0`, opset 17, 5 warmup + 30 timed iterations, public Ultralytics `bus.jpg`, 5 reference detections at `conf ≥ 0.25`):

### 1. `640×640` (`6.5 GFLOPs` — standard detection)

| Backend | Precision | Size (MB) | p50 (ms) | p95 (ms) | FPS (p50) | Speedup vs PT | Cosine Sim | Matched Boxes | Mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_cpu_fp32` | FP32 | 5.35 | 77.55 | 109.04 | 12.89 | 1.00× | 1.000000 | 5/5 | 1.0000 |
| `onnxruntime_cpu_fp32` | FP32 | 10.21 | 46.88 | 48.15 | 21.33 | **1.65×** | 1.000000 | 5/5 | 1.0000 |
| `onnxruntime_cpu_int8_dynamic` | INT8-dynamic | **2.89** | 46.45 | 62.38 | 21.53 | 1.67× | 0.999215 | 5/5 | 0.9864 |
| `onnxruntime_coreml_fp32` | FP32 (CoreML) | 10.21 | **17.04** | **21.65** | **58.68** | **4.55×** | 0.999999 | 5/5 | 0.9982 |

### 2. `320×320` (`1.6 GFLOPs` — high-rate tracker / edge regime)

| Backend | Precision | Size (MB) | p50 (ms) | p95 (ms) | FPS (p50) | Speedup vs PT | Cosine Sim | Matched Boxes | Mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_cpu_fp32` | FP32 | 5.35 | 26.73 | 31.42 | 37.41 | 1.00× | 1.000000 | 5/5 | 1.0000 |
| `onnxruntime_cpu_fp32` | FP32 | 10.09 | 12.99 | 15.44 | 76.98 | **2.06×** | 1.000000 | 5/5 | 1.0000 |
| `onnxruntime_cpu_int8_dynamic` | INT8-dynamic | **2.77** | 13.85 | 14.58 | 72.22 | 1.93× | 0.998838 | 5/5 | 0.9708 |
| `onnxruntime_coreml_fp32` | FP32 (CoreML) | 10.09 | **5.87** | **10.78** | **170.29** | **4.55×** | 0.999999 | 5/5 | 0.9966 |

### Practical Takeaways

1. **Dynamic INT8 PTQ is a storage win (`3.5×–3.6×` smaller ONNX), not an automatic latency win on Conv-heavy YOLO:** At `640×640`, dynamic `QUInt8` matches CPU FP32 p50 (`46.45 ms` vs `46.88 ms`) while worsening `p95` tail latency (`62.38 ms` vs `48.15 ms`). At `320×320`, per-op activation quantization overhead makes dynamic INT8 **6.6% slower** than CPU FP32 (`13.85 ms` vs `12.99 ms`) and lowers mean box IoU to `0.9708`. Real edge latency gains from INT8 require **static QDQ calibration** or **TensorRT INT8/FP16** on target hardware (e.g., Jetson Orin).
2. **Graph fusion & accelerator offload dominate latency:** Exporting to ONNX Runtime FP32 alone delivers **`1.65×–2.06×`** CPU speedup with zero box drift (`mean IoU = 1.0000`). Offloading `314 / 320` graph nodes across 5 partitions to `CoreMLExecutionProvider` reaches **`4.55×` speedup** (`58.7 FPS` at `640×640`, **`170.3 FPS`** at `320×320`) with `mean IoU ≥ 0.9966`.
3. **Output parity gates catch silent regressions:** Checking raw tensor cosine similarity alongside class-aware NMS box-IoU separates benign numerical noise (`max_abs_diff = 7.69` on raw anchor logits with `0.9982` box IoU) from genuine detection drops.

---

## Reproduce

```bash
git clone https://github.com/lyftium/yolo-onnx-edge-benchmark.git
cd yolo-onnx-edge-benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[bench,dev]"

# Run deterministic unit tests (CPU-only, no model downloads)
pytest -q

# Re-run the full PyTorch -> ONNX FP32 -> INT8 dynamic PTQ (+ CoreML on macOS) benchmark
yolo-edge-bench --model yolo11n.pt --imgsz 640 320 --warmup 5 --iters 30 --threads 4 --out results/edge_benchmark.json
```

---

## Limits

- **Single-image parity probe:** `detection_parity` measures exact output drift against PyTorch FP32 on a single public image (`bus.jpg`, 5 objects); it is a regression sanity check, not a full COCO `mAP@50–95` quantization audit.
- **No static QDQ or TensorRT run here:** Measured on Apple M1 Pro (`CPUExecutionProvider` and `CoreMLExecutionProvider`). NVIDIA Jetson / TensorRT FP16 & calibrated INT8 numbers will differ substantially and should be measured directly on target edge hardware.
- **Single-batch inference:** Batch size `1` synchronous latency only; pipelined async pre/post-processing and tracker association overhead are excluded.

---

## Links

`lyftium` · [GitHub Profile](https://github.com/lyftium) · [Portfolio](https://lyftium.github.io) · [VERICAD](https://github.com/lyftium/VERICAD)
