# Demo — YOLO ONNX edge benchmark

Inspect the published receipts, then run the CPU-only tests and the synthetic tracker benches. Quote latency, parity, and tracker figures only from the JSON files under [`results/`](../results/).

The published M1 Pro latency tables were recorded on Apple M1 Pro. A re-run on another machine will not match those files. The tracker **0 ID-switch** result is from **synthetic 2D trajectories**, not a real MOT score. The separate MOT17-09 receipt is one public pedestrian train sequence.

## Prerequisites

- Inspection: any text editor or `python3`; no model download
- Tests: Python 3.10+ and `pip install -e ".[dev]"`
- Tracker benches: a C++17 compiler and/or a Rust toolchain
- Full detection re-run: `pip install -e ".[bench,dev]"`, YOLO11n weights, and matching hardware; see the README Reproduce section

## Quick check

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

**Expected:** unit and Kalman-tracker tests pass. This path downloads no model weights.

## Read results

Start with the [Evidence](../README.md#evidence) index. The receipts are:

1. [`results/edge_benchmark.json`](../results/edge_benchmark.json) — backend latency, cosine similarity, detection parity, and the Python tracker receipt
2. [`results/cpp_tracker_benchmark.json`](../results/cpp_tracker_benchmark.json) — C++17 synthetic-trajectory tracker
3. [`results/rust_tracker_benchmark.json`](../results/rust_tracker_benchmark.json) — Rust synthetic-trajectory tracker
4. [`results/distillation_benchmark.json`](../results/distillation_benchmark.json) — teacher/student ablation on synthetic 32×32 chips
5. [`results/tiling_benchmark.json`](../results/tiling_benchmark.json) — VHR tiled inference on a 1920×1920 scene
6. [`results/model_registry.json`](../results/model_registry.json) — promotion gate (`candidate_verified` vs `sandbox_rejected`)
7. [`results/mlflow_runs_export.json`](../results/mlflow_runs_export.json) — dry-run MLflow export (`run_count: 17`)
8. [`results/mot17_09_frcnn_tracker.json`](../results/mot17_09_frcnn_tracker.json) — MOT17-09-FRCNN IDF1, ID switches, and tracker latency

Headline figures copied from those files, not remeasured here:

- Full-graph static INT8 QDQ at `640×640`: cosine `0.998386`, matched boxes `0/5`
- Mixed INT8 QDQ with FP32 head at `640×640`: `5/5`, mean IoU `0.9707`, `2.46×` vs PyTorch CPU
- CoreML FP32 at `320×320`: `232.88` FPS
- C++17 tracker: `0.875 µs` p50 / frame, **0 ID switches on synthetic 2D trajectories**
- Rust tracker: `0.916 µs` p50 / frame, **0 ID switches on synthetic 2D trajectories**
- MOT17-09-FRCNN: `n=525`, IDF1 `0.5138`, **35** ID switches, public FRCNN detections

## Tracker demo (synthetic 2D trajectories)

The published tracker bench uses deterministic constant-velocity boxes, Gaussian noise, and a 3-frame dropout. It is a Kalman + IoU mechanics check.

```bash
mkdir -p build && g++ -std=c++17 -O3 -Wall -Wextra -Werror cpp/bench_tracker.cpp -o build/bench_tracker
./build/bench_tracker --out /tmp/cpp_tracker_benchmark.json

(cd rust && cargo test --release && cargo run --release -- --out /tmp/rust_tracker_benchmark.json)
```

**Expected:** both binaries report `id_switches: 0` and `track_recall: 1.0000` on the synthetic sequence. Absolute microseconds depend on the host. Compare published microseconds only with [`results/cpp_tracker_benchmark.json`](../results/cpp_tracker_benchmark.json) and [`results/rust_tracker_benchmark.json`](../results/rust_tracker_benchmark.json).

## Public MOT17-09 score

This path downloads the official MOT17 labels archive and scores `EdgeKalmanTracker` on `MOT17-09-FRCNN` public Faster R-CNN detections.

```bash
pip install -e ".[dev]"
yolo-edge-mot --out /tmp/mot17_09_frcnn_tracker.json
```

**Expected:** `n_frames` is `525`. Quote published IDF1 and ID switches only from [`results/mot17_09_frcnn_tracker.json`](../results/mot17_09_frcnn_tracker.json).

## Optional full re-run

These commands match the recorded method. They overwrite local copies of the receipts; they do not change the published files unless you commit them.

```bash
pip install -e ".[bench,dev]"
yolo-edge-bench --model yolo11n.pt --imgsz 640 320 --warmup 5 --iters 30 --threads 4 --out /tmp/edge_benchmark.json
yolo-edge-gate --input results/edge_benchmark.json --out /tmp/model_registry.json
yolo-edge-distill --n-train 1200 --n-test 600 --epochs 15 --seed 42 --threads 4 --out /tmp/distillation_benchmark.json
```

Tiled inference needs the exported ONNX graphs from the detection re-run:

```bash
yolo-edge-tile --onnx-fp32 /path/to/yolo11n.onnx --onnx-int8-mixed /path/to/yolo11n_int8_qdq_fp32_head.onnx --out /tmp/tiling_benchmark.json
```

CI re-runs `yolo-edge-gate` on the committed [`results/edge_benchmark.json`](../results/edge_benchmark.json) and asserts parity with [`results/model_registry.json`](../results/model_registry.json).

## Limitations

- Detection calibration and parity use one image (`bus.jpg`) and 5 reference boxes. This is not a production INT8 release and not a dataset `mAP` score.
- Hardware is Apple M1 Pro (`CPUExecutionProvider` and `CoreMLExecutionProvider`). Jetson / TensorRT numbers were not measured here.
- Tracker **0 ID switches** and **1.0000** recall are from synthetic 2D constant-velocity trajectories. They are not a real MOT score, not crowded re-ID, and not camera ego-motion.
- The MOT17-09 result is one public pedestrian train sequence with public FRCNN detections. It is not drone tracking, not multi-sensor fusion, and not a production tracker score.
- Distillation chips and the tiling canvas are synthetic scenes.
- Quote published numbers only from the result JSON files listed above.
