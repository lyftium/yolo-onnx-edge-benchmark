# Edge computer vision | What changes when YOLO runs in INT8?

**512 labelled images · 3,767 objects · three CPU exports.** On a COCO validation subset, mixed INT8 reduced median inference time from 23.03 to 14.76 ms. It also missed 175 more objects than FP32. Full INT8 reached 99.13% precision while finding just 9.11% of the labelled objects.

[Read the paired experiment](docs/paired-coco.md) · [Precision-mode comparison (PTQ vs QAT)](docs/precision-modes.md) · [Inspect image-level counts](results/paired.json) · [Recompute uncertainty](src/yolo_edge_bench/paired_report.py)

### Also measured in this repository

| Experiment | Headline measurement | Raw receipt |
|---|---|---|
| **Real NWPU VHR-10 public satellite imagery (T4)** | SHA-256-disjoint `520/130` 10-class satellite split: `RT-DETR-L` **`0.9646` mAP@50** (`47.0 ms`), `YOLO11m` **`0.6528` mAP@50-95** (`16.9 ms`, `2.77×` faster), `YOLO11n` `0.9346` mAP@50 (`13.0 ms`, `76.9 FPS`); `2×2` tiling lifted small-object recall **`91.1% → 100.0%`** (`+8.89 pp`, `20.6 ms`). | [`results/nwpu_vhr10_imint_t4.json`](results/nwpu_vhr10_imint_t4.json) |
| **Real VisDrone2019-DET aerial tiling & pseudo-label self-training (T4)** | Zero-leakage sequence-grouped UAV split (`800/200` imgs, `67%` small `<32² px` objects): `2×2` overlapping tiling lifted `YOLO11n` small-object recall **`+12.51 pp`** (`20.0% → 32.5%`, `21.6 ms` p50) and the pseudo-label student reached **`+13.28 pp`** with tiling (`20.8% → 34.1%`, `23.6 ms`). Training on `960px` teacher pseudo-boxes did **not** beat the baseline: mAP@50 `0.1594 → 0.1570` (`-0.24 pp`), precision `0.487 → 0.369`, recall `+0.40 pp`. | [`results/visdrone_distill_tiling_t4.json`](results/visdrone_distill_tiling_t4.json) |
| **VHR `1920×1920` overlapping tiling (synthetic)** | 16-tile `20%`-overlap cross-tile NMS lifted small-object recall from `0.75` (`15/20`, `55.2 ms`) to **`1.00`** (`20/20`, IoU `0.9312`) FP32 and `0.90` (`18/20`) mixed INT8. | [`results/tiling_benchmark.json`](results/tiling_benchmark.json) |
| **CNN+NMS vs. NMS-free Transformer (T4)** | `YOLO11n` (`2.62M`, ONNX CUDA `9.37 ms` / `106.8 FPS`, `0.6737` mAP@50) vs. `RT-DETR-L` (`32.97M`, FP16 `47.64 ms` / `21.0 FPS`, `0.8491` mAP@50) on `coco128`. | [`results/yolo11_vs_rtdetr_t4.json`](results/yolo11_vs_rtdetr_t4.json) |
| **Teacher → Student distillation (EO/IR)** | `70.3×` param compression (`601K → 8.55K`, `34.9 KB` ONNX) and `46.2×` ORT speedup (`35.5 µs`); honest `+0.17 pp` capacity-gap finding vs. scratch under noise. | [`results/distillation_benchmark.json`](results/distillation_benchmark.json) |
| **Native tracker + MLflow/CI promotion gate** | C++17 (`0.875 µs`) & Rust `forbid(unsafe_code)` (`0.916 µs`) Kalman trackers (`0` IDSW, synthetic), automated `yolo-edge-gate` CI drift check, and `17`-run MLflow export. | [`results/model_registry.json`](results/model_registry.json) · [`mlflow_runs_export.json`](results/mlflow_runs_export.json) |

## Does FP16 improve latency on a Tesla T4?

I ran two TensorRT engines on the same 64 COCO images. Allowing FP16 cut the median from 1.70 to 1.38 ms, but the 95th percentile rose from 1.71 to 2.48 ms and the 99th percentile from 1.724 to 2.484 ms. All 47 calls above 2 ms fell in the first measured FP16 pass.

[See the five passes](https://lyftium.github.io/#gpu-replay) · [Reproduce on Kaggle](docs/gpu.md) · [Raw GPU measurements](results/tensorrt.json) · [Offline Jetson protocol, hardware test pending](docs/embedded.md)

## Would it keep up at 60 fps?

I implemented YOLO11n inference and class-aware filtering in C++17. On an M1 Pro CPU, mixed INT8 finished within 16.67 ms on 495 of 512 images. FP32 did so on zero. The 99th percentile was 19.428 ms for mixed INT8 and 31.707 ms for FP32. Neither timing includes camera capture or preprocessing.

[Change the frame rate](https://lyftium.github.io/#frame-budget) · [Reproduce the native run](docs/native.md) · [C++ source](cpp/detect.cpp)

## Why I tested more than one image

I benchmarked YOLO11n exports against PyTorch FP32 and built two automated checks for deployment candidates. At 640 × 640, nearly identical tensor similarity scores hid a large difference in what the detector actually returned.

| ONNX Runtime CPU export | Median latency | Cosine similarity | Matched FP32 boxes | Extra boxes |
|---|---:|---:|---:|---:|
| Full INT8 QDQ | 24.413 ms | 0.998386 | 0/5 | 0 |
| INT8 with FP32 detection head | 31.043 ms | 0.998412 | 5/5 | 2 |

The mixed model recovered every reference box, yet returned seven boxes. The two additional predictions require investigation. FP32 output is a comparison baseline, not human ground truth.

## Replay the decision without model weights

From the repository root on macOS or Linux, run

```bash
PYTHONPATH=src python -m yolo_edge_bench.registry
PYTHONPATH=src python -m yolo_edge_bench.registry --strict-boxes
```

The [original policy](results/model_registry.json) checks recall, matched overlap, speed and latency. Four of ten alternatives passed across two resolutions. The [strict policy](results/model_registry_strict.json) also requires a nonempty one-to-one match with no extra boxes. Two passed. These decisions cover the [saved benchmark](results/edge_benchmark.json) only. Field deployment would require labelled images across scenes, operating conditions and target devices.

[Compare the code](src/yolo_edge_bench/registry.py) · [Regression tests](tests/test_registry.py) · [C++ tracker](cpp) · [Rust tracker](rust)

[![CI](https://github.com/lyftium/yolo-onnx-edge-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/lyftium/yolo-onnx-edge-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Demo](docs/DEMO.md) · [Evidence](#evidence)

Reproducible edge-deployment benchmark comparing **PyTorch CPU FP32**, **ONNX Runtime CPU FP32**, **Dynamic INT8 PTQ**, **Full-Graph Static INT8 QDQ**, **Mixed-Precision Static INT8 QDQ (FP32 Detect/DFL Head)**, and **CoreML FP32** on public **`YOLO11n`** (`2.62M` params) across standard (`640×640`) and high-rate tracker (`320×320`) resolutions—paired with a lightweight **constant-velocity Kalman + IoU multi-target tracker** (`EdgeKalmanTracker`).

The published tracker **0 ID-switch** result is from **synthetic 2D trajectories** (60 frames × 6 moving targets, 3-frame dropout). It is a Kalman + IoU mechanics check, not a real MOT score. Raw receipts: [Evidence](#evidence).

Every backend is gated on **artifact footprint (`MB`)**, **warmup-excluded `p50` / `p95` latency and `FPS`**, **raw head tensor cosine similarity**, and **class-aware NMS box-IoU detection parity** against PyTorch FP32.

<p align="center">
  <img alt="YOLO11n ONNX Edge Latency and Mixed-Precision INT8 QDQ Detection Recovery Benchmark" src="assets/edge-benchmark-chart.svg" width="100%" />
</p>

---

## Key Empirical Findings (Apple M1 Pro, 4 CPU Threads)

Measured directly from [`results/edge_benchmark.json`](results/edge_benchmark.json) (`Python 3.11.3`, `torch 2.14.1`, `onnx 1.17.0`, `onnxruntime 1.31.0`, opset 17, 5 warmup + 30 timed iterations, Ultralytics `bus.jpg`, 5 reference detections at `conf ≥ 0.25`):

### 1. `640×640` (`6.5 GFLOPs` — standard detection)

| Backend | Precision | Size (MB) | p50 (ms) | p95 (ms) | FPS (p50) | Speedup vs PT | Cosine Sim | Matched Boxes | Mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_cpu_fp32` | FP32 | 5.35 | 76.51 | 81.73 | 13.07 | 1.00× | 1.000000 | 5/5 | 1.0000 |
| `onnxruntime_cpu_fp32` | FP32 | 10.21 | 46.10 | 48.74 | 21.69 | 1.66× | 1.000000 | 5/5 | 1.0000 |
| `onnxruntime_cpu_int8_dynamic` | INT8-dynamic | **2.89** | 48.88 | 70.96 | 20.46 | 1.57× | 0.999215 | 5/5 | 0.9864 |
| `onnxruntime_cpu_int8_static_qdq` | INT8-static-QDQ | 2.97 | 24.41 | 26.06 | 40.96 | 3.13× | 0.998386 | **0/5** | **0.0000** |
| `onnxruntime_cpu_int8_qdq_fp32_head` | **INT8-QDQ (FP32 head)** | **4.28** | **31.04** | **33.26** | **32.21** | **2.46×** | 0.998412 | **5/5** *(7 cand)* | **0.9707** |
| `onnxruntime_coreml_fp32` | FP32 (CoreML) | 10.21 | **18.54** | **25.32** | **53.93** | **4.13×** | 0.999999 | **5/5** | **0.9982** |

### 2. `320×320` (`1.6 GFLOPs` — high-rate tracker / edge regime)

| Backend | Precision | Size (MB) | p50 (ms) | p95 (ms) | FPS (p50) | Speedup vs PT | Cosine Sim | Matched Boxes | Mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_cpu_fp32` | FP32 | 5.35 | 27.75 | 31.74 | 36.04 | 1.00× | 1.000000 | 5/5 | 1.0000 |
| `onnxruntime_cpu_fp32` | FP32 | 10.09 | 12.46 | 12.74 | 80.28 | 2.23× | 1.000000 | 5/5 | 1.0000 |
| `onnxruntime_cpu_int8_dynamic` | INT8-dynamic | **2.77** | 13.87 | 14.40 | 72.09 | 2.00× | 0.998838 | 5/5 | 0.9708 |
| `onnxruntime_cpu_int8_static_qdq` | INT8-static-QDQ | 2.90 | 7.18 | 8.92 | 139.22 | 3.86× | 0.997524 | **3/5** | **0.8593** |
| `onnxruntime_cpu_int8_qdq_fp32_head` | **INT8-QDQ (FP32 head)** | **4.16** | **8.93** | **9.15** | **111.96** | **3.11×** | 0.997524 | **5/5** *(6 cand)* | **0.9654** |
| `onnxruntime_coreml_fp32` | FP32 (CoreML) | 10.09 | **4.29** | **7.57** | **232.88** | **6.46×** | 0.999999 | **5/5** | **0.9966** |

### 3. Detect + Track Budget (`EdgeKalmanTracker` — Python/NumPy vs. C++17 vs. Rust)

**Synthetic 2D trajectories, not a real MOT score.** A 6-state constant-velocity Kalman filter (`[cx, cy, w, h, vx, vy]`) + class-aware IoU association implemented identically in **Python/NumPy** ([`src/yolo_edge_bench/tracker.py`](src/yolo_edge_bench/tracker.py)), zero-allocation **header-only C++17** ([`cpp/kalman_tracker.hpp`](cpp/kalman_tracker.hpp), `-O3 -Wall -Wextra -Werror`), and zero-dependency **memory-safe Rust** ([`rust/src/lib.rs`](rust/src/lib.rs), `#![forbid(unsafe_code)]`, `--release`), evaluated over **60 frames × 6 moving targets** with a **3-frame full detection dropout** on 2 targets. The **0** ID-switch column below is that synthetic sequence:

| Implementation | p50 / frame | p95 / frame | Speedup | ID Switches | Track Recall (`IoU ≥ 0.50`) | Raw Receipt |
|---|---:|---:|---:|---:|---:|---|
| Python / NumPy (`tracker.py`) | `191.0 µs` (`0.191 ms`) | `206.0 µs` | 1.0× | **0** | **1.0000** | [`results/edge_benchmark.json`](results/edge_benchmark.json) |
| **C++17 `-O3`** (`kalman_tracker.hpp`, 12,000 timed frames) | **`0.875 µs`** (`0.0009 ms`) | **`0.958 µs`** | **`218×`** | **0** | **1.0000** | [`results/cpp_tracker_benchmark.json`](results/cpp_tracker_benchmark.json) |
| **Rust `--release`** (`#![forbid(unsafe_code)]`, 12,000 timed frames) | **`0.916 µs`** (`0.0009 ms`) | **`1.125 µs`** | **`209×`** | **0** | **1.0000** | [`results/rust_tracker_benchmark.json`](results/rust_tracker_benchmark.json) |

Combined `320×320` edge Detect + Track budget on M1 Pro: **`~4.29 ms/frame` (`~233 FPS`)** with CoreML + C++17/Rust tracker, or **`~8.93 ms/frame` (`~112 FPS`)** with CPU Mixed INT8-QDQ + C++17/Rust tracker.

### 4. Teacher → Student Knowledge Distillation Ablation (`yolo-edge-distill`)

Controlled 3-way ablation ([`src/yolo_edge_bench/distill.py`](src/yolo_edge_bench/distill.py), receipt [`results/distillation_benchmark.json`](results/distillation_benchmark.json)) on `1,200` train / `600` test noisy `32×32` 6-class EO/IR-like target chips (`fixed_wing`, `quadrotor`, `helicopter`, `ground_vehicle`, `decoy_flare`, `background_clutter`), comparing a `601K`-param `TeacherResNet` against an `8.55K`-param depthwise-separable `EdgeStudentNet` trained from scratch (CE) vs. distilled (Hinton KL logit distillation `T=3.0`, `α_kl=0.65` + intermediate cosine feature projection `α_feat=0.35`):

| Model | Params | ONNX Size | ORT CPU p50 | Speedup | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| `teacher_resnet` | 601,062 | `2,347.9 KB` | `1,641.9 µs` | 1.0× | `0.7433` | `0.7445` |
| `student_scratch` (CE only) | **8,550** (`70.3×` smaller) | **`34.9 KB`** (`67.3×`) | **`35.5 µs`** | **`46.2×`** | `0.5983` | `0.5950` |
| `student_distilled` (KL + feat) | **8,550** (`70.3×` smaller) | **`34.9 KB`** (`67.3×`) | **`35.5 µs`** | **`46.2×`** | `0.6000` | `0.5925` |

- **Honest capacity-gap finding:** At `70.3×` parameter compression under heavy sensor noise (`σ=0.24`), single-stage logit+feature KD delivered a flat `+0.17 pp` accuracy / `-0.25 pp` macro-F1 delta over scratch (`80.7%` teacher retention) — illustrating the teacher–student capacity gap where an intermediate TA/larger student or longer schedule is needed to close the remaining accuracy gap.

### 5. Model Lifecycle Registry & Automated CI Promotion Gate

To prevent silent quantization regressions from reaching target hardware, [`src/yolo_edge_bench/registry.py`](src/yolo_edge_bench/registry.py) (`yolo-edge-gate`) hashes the model, hardware, runtime versions, and evaluation config (`config_sha256`) and promotes or blocks each runtime artifact into [`results/model_registry.json`](results/model_registry.json) (`sandbox_rejected` vs. `candidate_verified`):

- **Blocked in sandbox (`sandbox_rejected`):** `onnxruntime_cpu_int8_static_qdq` at both `640²` (`recall_vs_ref=0.00 < 1.00`) and `320²` (`recall_vs_ref=0.60 < 1.00`, `mean_iou=0.8593 < 0.95`), plus `onnxruntime_cpu_fp32` / `int8_dynamic` (miss latency/speedup budgets).
- **Promoted (`candidate_verified`):** `onnxruntime_cpu_int8_qdq_fp32_head` and `onnxruntime_coreml_fp32` at both `640²` and `320²`.
- **CI drift check:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) re-runs `yolo-edge-gate` on every push and asserts exact parity with `results/model_registry.json`.
- **MLflow tracking export (`yolo-edge-mlflow`):** [`src/yolo_edge_bench/mlflow_logger.py`](src/yolo_edge_bench/mlflow_logger.py) converts every backend, KD ablation, and C++17/Rust tracker receipt into MLflow runs (`config_sha256`, `lifecycle_stage` tags, metrics, artifacts) — verified in CI via `--dry-run` ([`results/mlflow_runs_export.json`](results/mlflow_runs_export.json)) and ready for live `--tracking-uri` logging when `mlflow` is installed.

### 6. VHR Overlapping Tiled Inference & Cross-Tile NMS (`yolo-edge-tile`)

For Very-High-Resolution (VHR) rasters (satellite EO/SAR tiles, NDT radiography, large-format engineering sheets), [`src/yolo_edge_bench/tiling.py`](src/yolo_edge_bench/tiling.py) runs clamped overlapping `640×640` sliding-window tiles (`20%` overlap) with class-aware cross-tile NMS + boundary containment merging. Measured on a `1920×1920` scene with `20` embedded small targets ([`results/tiling_benchmark.json`](results/tiling_benchmark.json)):

| Mode | Tiles | Small-Object Recall | Matched / Ref | Mean IoU | Total Latency |
|---|---:|---:|---:|---:|---:|
| `full_frame_downscale_fp32` (`1920 → 640`) | 1 | `0.7500` | `15/20` | `0.8556` | `55.2 ms` |
| **`tiled_overlap20_fp32`** (cross-tile NMS) | 16 | **`1.0000` (`+25.0 pp`)** | **`20/20`** | **`0.9312`** | `982.0 ms` |
| `tiled_overlap20_int8_qdq_fp32_head` | 16 | `0.9000` (`+15.0 pp`) | `18/20` | `0.9328` | `1,405.6 ms` |

---

## Practical Takeaways

1. **Cosine similarity alone hides catastrophic INT8 quantization failure:** Full-graph MinMax Static INT8 QDQ scored `cosine_sim = 0.9984` at `640×640` while collapsing box/confidence decoding to **`0/5` detections** (`3/5` at `320×320`) because quantizing the Distribution Focal Loss (DFL) head destroys post-sigmoid calibration.
2. **Mixed-precision QDQ (excluding the 84 `/model.23/` Detect/DFL nodes) fixes parity while preserving CPU INT8 speedups:** Keeping the final detection head in FP32 recovers **`5/5` detections** (`mean IoU = 0.9707` at `640²`, `0.9654` at `320²`), shrinks the ONNX file **`2.4×`** (`4.28 MB` / `4.16 MB`), and still achieves **`2.46×–3.11×` speedup over PyTorch CPU** (`32.2 FPS` at `640²`, `112.0 FPS` at `320²`).
3. **Dynamic INT8 PTQ is a size optimization (`3.5×` smaller), not an ARM CPU latency win:** Per-op activation quantization overhead makes dynamic INT8 slower than CPU FP32 (`48.88 ms` vs `46.10 ms` at `640²`; `13.87 ms` vs `12.46 ms` at `320²`).
4. **Tracker math is negligible next to inference:** On the synthetic 2D trajectories, constant-velocity Kalman coasting + IoU matching adds `< 0.20 ms` per frame and records **0** ID switches through the 3-frame dropout. That is not a real MOT score.

---

## Reproduce

```bash
git clone https://github.com/lyftium/yolo-onnx-edge-benchmark.git
cd yolo-onnx-edge-benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[bench,dev]"

# Run deterministic unit & Kalman tracker tests (CPU-only, no model downloads)
pytest -q

# Compile & run the zero-dependency C++17 Kalman tracker benchmark (-O3 -Werror)
mkdir -p build && c++ -std=c++17 -O3 -Wall -Wextra -Werror cpp/bench_tracker.cpp -o build/bench_tracker
./build/bench_tracker --out results/cpp_tracker_benchmark.json

# Test & run the zero-dependency memory-safe Rust Kalman tracker benchmark (--release)
(cd rust && cargo test --release && cargo run --release -- --out ../results/rust_tracker_benchmark.json)

# Re-run the full PyTorch -> ONNX FP32 / Dynamic INT8 / Static QDQ / Mixed QDQ / CoreML + Tracker benchmark
yolo-edge-bench --model yolo11n.pt --imgsz 640 320 --warmup 5 --iters 30 --threads 4 --out results/edge_benchmark.json
yolo-edge-gate --input results/edge_benchmark.json --out results/model_registry.json

# Re-run the Teacher -> Student Knowledge Distillation ablation & ONNX Runtime CPU profile
yolo-edge-distill --n-train 1200 --n-test 600 --epochs 15 --seed 42 --threads 4 --out results/distillation_benchmark.json
```

---

## Limits

- **Calibration & parity scope:** Static QDQ calibration uses 6 deterministic augmentations of a single image (`bus.jpg`), and `detection_parity` checks output drift on 5 objects (also noting mixed QDQ emitted 1–2 extra low-threshold candidates). A production INT8 release requires a representative 100–500 image calibration set and full dataset `mAP@50–95` validation.
- **Target hardware:** The CPU tables in this section were measured on Apple M1 Pro (`CPUExecutionProvider` and `CoreMLExecutionProvider`). TensorRT FP32 and FP16-allowed engines were measured separately on a Tesla T4 ([`results/tensorrt.json`](results/tensorrt.json)). TensorRT INT8 and Jetson hardware were not measured and must be profiled on target silicon.
- **Tracker scope:** Evaluated on synthetic 2D constant-velocity trajectories with Gaussian box noise and a 3-frame dropout; nonlinear maneuvers, camera ego-motion, and crowded appearance-based re-ID are not tested here. The published **0** ID-switch figures are not a real MOT score.

---

## Evidence

Quote published numbers only from these result files. Walkthrough: [Demo](docs/DEMO.md).

| File | What it records | Boundary |
|---|---|---|
| [`results/edge_benchmark.json`](results/edge_benchmark.json) | Backend latency, cosine similarity, detection parity, Python tracker receipt | Single-image `bus.jpg` calibration; tracker rows are synthetic 2D trajectories |
| [`results/cpp_tracker_benchmark.json`](results/cpp_tracker_benchmark.json) | C++17 tracker latency and ID switches | Synthetic 2D trajectories; **0** ID switches is not a real MOT score |
| [`results/rust_tracker_benchmark.json`](results/rust_tracker_benchmark.json) | Rust tracker latency and ID switches | Synthetic 2D trajectories; **0** ID switches is not a real MOT score |
| [`results/distillation_benchmark.json`](results/distillation_benchmark.json) | Teacher / scratch / distilled accuracy, size, and CPU latency | Synthetic 32×32 chips |
| [`results/tiling_benchmark.json`](results/tiling_benchmark.json) | Full-frame vs overlapping tiled small-object recall | Synthetic 1920×1920 canvas with 20 embedded targets |
| [`results/model_registry.json`](results/model_registry.json) | Promotion gate over the edge-benchmark receipt | CI asserts this file matches a live `yolo-edge-gate` run |
| [`results/mlflow_runs_export.json`](results/mlflow_runs_export.json) | Dry-run MLflow export (`run_count: 17`) | Export of the receipts above; not a live tracking server |
| [`results/precision_modes.json`](results/precision_modes.json) | Unified 512-COCO precision-mode comparison (FP32 / PTQ / pending QAT) with own & delta 95% CIs | Single operating point (`conf=0.25`); EO/IR KD and T4 TensorRT kept in separate non-comparable blocks |
| [`results/paired.json`](results/paired.json) | Per-image counts and CPU latency for FP32, full INT8 and mixed INT8 on 512 COCO images | Apple M1 Pro Python run; one timed call per image |
| [`results/paired_summary.json`](results/paired_summary.json) | Pooled precision, recall, F1, paired F1 intervals and p50 / p95 latency | Recomputed from `results/paired.json` |
| [`results/native_cpu.json`](results/native_cpu.json) | C++17 per-image latency and counts for FP32 and mixed INT8, plus model hashes | Includes filtering; different runtime and timer from the Python paired run |
| [`results/tensorrt.json`](results/tensorrt.json) | Tesla T4 TensorRT FP32 and FP16-allowed timings over five passes, plus per-image counts | 64-image diagnostic subset; TensorRT INT8 not measured |
| [`results/yolo11_vs_rtdetr_t4.json`](results/yolo11_vs_rtdetr_t4.json) | Tesla T4 CNN+NMS (`yolo11n.pt`) vs. NMS-free Transformer (`rtdetr-l.pt`) Pareto receipt | `coco128` 128-image smoke validation split (not COCO val2017); warmup excluded |
| [`results/visdrone_distill_tiling_t4.json`](results/visdrone_distill_tiling_t4.json) | Real VisDrone2019-DET aerial Teacher (`YOLO11m`) vs. Student (`YOLO11n`) baseline & pseudo-label self-training + `2×2` overlapping tiling receipt | Sequence-grouped zero-leakage subset (`800` train / `200` val, `47`/`28` disjoint flight sequences, 12 epochs, Tesla T4) |
| [`results/nwpu_vhr10_imint_t4.json`](results/nwpu_vhr10_imint_t4.json) | Real NWPU VHR-10 10-class public satellite imagery benchmark (`YOLO11n` / `YOLO11m` / `RT-DETR-L`) + per-class AP@50 + `2×2` tiling | SHA-256-disjoint `80/20` split (`520` train / `130` val, `3,044` / `852` GT boxes, 25 epochs, Tesla T4) |

### Real Public Satellite Imagery Overhead Detection — NWPU VHR-10 (Tesla T4)

Measured via [`scripts/kaggle_nwpu_vhr10_imint_t4.py`](scripts/kaggle_nwpu_vhr10_imint_t4.py) on **NWPU VHR-10** (`results/nwpu_vhr10_imint_t4.json`, `image_sha_overlap = 0`, `zero_leakage = true`, `520` train / `130` val images, `3,044` / `852` horizontal GT boxes across 10 geospatial classes; `25` epochs, `imgsz=640`, `seed=42`):

| Model | Arch | Params | `mAP@50` | `mAP@50-95` | `airplane` / `ship` / `storage_tank` / `harbor` / `bridge` / `vehicle` AP@50 | T4 FP16 p50 (FPS) |
|---|---|---:|---:|---:|---|---:|
| `yolo11n` | CNN + NMS | **2.61M** (`12.6×` smaller) | `0.9346` | `0.6066` | `0.988` / `0.829` / `1.000` / `0.933` / `0.863` / `0.899` | **`13.01 ms`** (`76.9`) |
| `yolo11m` | CNN + NMS | 20.06M | `0.9562` | **`0.6528`** | `1.000` / `0.857` / `1.000` / **`0.950`** / `0.845` / **`0.962`** | `16.95 ms` (`59.0`) |
| `rtdetr_l` | Hybrid Transformer (NMS-free) | 32.83M | **`0.9646`** | `0.6513` | `1.000` / **`0.901`** / `1.000` / `0.921` / **`0.899`** / `0.959` | `47.02 ms` (`21.3`) |

- **Speed–accuracy Pareto:** `YOLO11m` matched `RT-DETR-L` on `mAP@50-95` (`0.6528` vs. `0.6513`) at **`2.77×` lower latency** (`16.95` vs. `47.02 ms`). `RT-DETR-L` won overall `mAP@50` (`0.9646`) and elongated/maritime classes (`ship` `0.9005` vs. `0.8565`, `bridge` `0.8989` vs. `0.8449`).
- **Real satellite `2×2` overlapping tiling (`YOLO11n`, 130 val imgs):** lifted small-object (`<32² px`) recall from **`91.11%` (`41/45`) → `100.0%` (`45/45`, `+8.89 pp`)** and overall recall `93.90% → 94.37%` at `20.64 ms` p50 (`+4.22 ms`), while reducing precision `0.9153 → 0.7302` due to uncalibrated tile-boundary duplicates at `IoU=0.50`.

### Real Aerial UAV Detection, Pseudo-Label Self-Training & Tiling — VisDrone2019-DET (Tesla T4)

Measured via [`scripts/kaggle_visdrone_distill_t4.py`](scripts/kaggle_visdrone_distill_t4.py) on **VisDrone2019-DET** (`results/visdrone_distill_tiling_t4.json`, `10` aerial classes, strictly grouped by drone flight sequence with `sequence_overlap = 0`, `800` train / `200` val images, `15,160` val GT boxes of which `10,153` (`66.97%`) are small `<32×32 px` objects; `12` epochs, `imgsz=640`, `seed=42`):

| Model | Params | Weights | `mAP@50` | `mAP@50-95` | Precision | Recall | T4 FP16 p50 (FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `teacher_yolo11m` | 20.06M | 38.6 MB | `0.2548` | `0.1537` | `0.3983` | `0.2734` | `18.31 ms` (`54.6`) |
| `student_yolo11n_baseline` | **2.61M** (`7.69×` smaller) | **5.23 MB** | `0.1594` | `0.0914` | `0.4867` | `0.1916` | `14.45 ms` (`69.2`) |
| `student_yolo11n_distilled` — pseudo-label self-training (`+5,117` 960px teacher boxes; key name kept for receipt compatibility) | **2.61M** (`7.69×` smaller) | **5.23 MB** | `0.1570` (`-0.24 pp`) | `0.0906` (`-0.08 pp`) | `0.3691` | `0.1956` (`+0.40 pp`) | **`13.67 ms`** (`73.2`, `1.34×`) |

Real aerial `2×2` overlapping tiling (`20%` overlap + class-aware cross-tile NMS, `conf=0.25`, `IoU=0.50`) on 40 held-out VisDrone val frames (`2,012` GT boxes, `1,303` small `<32² px` boxes):

| Student & Inference Mode | Small-Object Recall (`<32² px`) | Overall Recall | Overall Precision | T4 p50 Latency |
|---|---:|---:|---:|---:|
| `student_baseline` · full-frame `640` | `0.2003` (`261/1,303`) | `0.3598` (`724/2,012`) | `0.7126` | `16.88 ms` |
| `student_baseline` · **`2×2` overlapping tiles** | **`0.3254` (`+12.51 pp`)** (`424/1,303`) | **`0.4612` (`+10.14 pp`)** | `0.6471` | `21.59 ms` |
| `student_distilled` · full-frame `640` | `0.2080` (`271/1,303`) | `0.3628` (`730/2,012`) | `0.6530` | `18.82 ms` |
| `student_distilled` · **`2×2` overlapping tiles** | **`0.3408` (`+13.28 pp`)** (`444/1,303`) | **`0.4712` (`+10.84 pp`)** | `0.5888` | `23.57 ms` |

- **Empirical takeaway:** On real high-altitude aerial imagery where two-thirds of targets are `<32² px`, `2×2` overlapping tiling was the dominant recall lever (`+12.51` to `+13.28 pp` small-object recall at `+4.7 ms` T4 latency). Pseudo-label self-training on hard teacher boxes (`conf >= 0.35`, `+5,117` boxes; this is not soft-target knowledge distillation) shifted the student operating point toward higher small-object recall (`444` vs. `424` small objects tiled; `+0.40 pp` val recall) while reducing precision (`0.4867 → 0.3691`), leaving `mAP@50-95` flat (`-0.08 pp`) — so it is reported as a negative result. True soft-target or feature-level distillation (e.g. CWD) on this detector has not been measured yet.

### CNN + NMS (`yolo11n`) vs. NMS-free Transformer (`rtdetr-l`) — Tesla T4 (`coco128`, `imgsz=640`)

Measured via `scripts/kaggle_yolo11_vs_rtdetr_t4.py` on Kaggle **Tesla T4** (`results/yolo11_vs_rtdetr_t4.json`; batch size 1, 10 warmup + 40 PyTorch / 30 ONNX timed iterations, `CUDAExecutionProvider` active):

| Detector | Arch | Params | ONNX MB | `mAP@50` / `mAP@50-95` | PyTorch FP32 p50 (FPS) | PyTorch FP16 p50 (FPS) | ONNX CUDA p50 (FPS) | Peak CUDA MB (FP32 / FP16) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `yolo11n.pt` | CNN + NMS | 2.62M | 10.21 | `0.6737` / `0.5059` | **10.39 ms** (`96.2`) | 13.49 ms (`74.1`) | **9.37 ms** (`106.8`) | 81.8 / 52.1 |
| `rtdetr-l.pt` | Hybrid Transformer (NMS-free) | 32.97M | 122.76 | **`0.8491` / `0.6538`** | 50.60 ms (`19.8`) | **47.64 ms** (`21.0`) | 50.38 ms (`19.9`) | 262.2 / 168.5 |

- At batch size 1 on T4, `rtdetr-l` gains **`+0.1479 mAP@50-95`** over `yolo11n` at `5.4×` higher ONNX CUDA latency (`50.38` vs. `9.37 ms`) and `12×` larger ONNX footprint.
- On tiny `yolo11n`, PyTorch FP16 was slower than FP32 (`13.49` vs. `10.39 ms`, kernel/cast overhead) while reducing peak VRAM by `36%`; ONNX Runtime CUDA was fastest (`9.37 ms`, `106.8 FPS`).
- *Caveat:* `coco128` is a small 128-image smoke validation split (pretrained weights), not a full COCO `val2017` evaluation.

---

## Links

[Demo](docs/DEMO.md) · [Evidence](#evidence) · `lyftium` · [GitHub Profile](https://github.com/lyftium) · [Website](https://lyftium.github.io) · [VERICAD](https://github.com/lyftium/VERICAD)
