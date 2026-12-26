# TensorRT replay on Kaggle

This experiment isolates the time for a GPU to run YOLO11n when a single 320 × 320 image is already in device memory. It uses NVIDIA TensorRT directly through Python. The [C++ CPU replay](native.md) includes filtering and uses a different timer, so a speedup ratio across the two would be misleading.

## Faster median, slower tail

On a Kaggle Tesla T4 with TensorRT 10.13.3.9, enabling FP16 lowered median latency by 19%. **All 47 calls above 2 ms occurred during the first measured FP16 pass.** Even after 20 warmups, the median moved from 2.476 ms to 1.112 ms across five passes. The reason is unresolved. I would repeat with interleaved engines and GPU clock telemetry before setting a latency target.

| Engine | Median | 95th percentile | 99th percentile | Calls over 2 ms |
|---|---:|---:|---:|---:|
| FP32 | 1.700 ms | 1.715 ms | 1.724 ms | 0 / 320 |
| FP16 allowed | 1.375 ms | 2.478 ms | 2.484 ms | 47 / 320 |

| Median in ms | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Pass 5 |
|---|---:|---:|---:|---:|---:|
| FP32 | 1.699 | 1.701 | 1.689 | 1.702 | 1.701 |
| FP16 allowed | 2.476 | 1.390 | 1.375 | 1.116 | 1.112 |

Both engines matched **171 of 440** labelled objects, missed 269 and produced 62 unmatched predictions. Per-image counts agreed across all 64 images. Coordinates and scores can differ even when the counts agree.

[Raw timings and counts](../results/tensorrt.json) · [Verification tests](../tests/test_gpu_report.py) · [View the chart](https://lyftium.github.io/#gpu-replay)

## Design

- Keep the first 64 evaluation images from the [paired benchmark](paired-coco.md), after skipping 32 calibration images. These 64 images are a diagnostic subset.
- Build two engines from one FP32 ONNX file. Disable TF32 in both. Allow FP16 in the second engine. TensorRT chooses layer precision, so FP16 may be mixed with FP32.
- Execute 20 warmups and five passes over the 64 images per engine, batch size one. Measure host wall time from enqueue through CUDA stream synchronization. Exclude engine build, image preparation, host transfers and decoding. FP32 runs first, so order and clocks can affect differences.
- Score the last pass locally with the same class-aware suppression, confidence cutoff of 0.25 and matching IoU of 0.50 as the CPU experiment. Repeated timings are correlated. Only 64 distinct images contribute labels.

[Repeat offline on a Jetson](embedded.md) · Device validation pending

## Reproduce

1. From the repository root, complete the [paired setup](paired-coco.md) to produce the scratch directory. Run `python cpp/prepare_gpu.py scratch/val.parquet scratch/images.npz`.
2. Place only `images.npz` and `yolo11n.onnx` from scratch in a private Kaggle input. Run [replay_gpu.py](../cpp/replay_gpu.py) with GPU and internet enabled for the dependency installation.
3. Download the resulting `timings.json`, `fp32.npy` and `fp16_allowed.npy` into scratch. Run `python cpp/score_gpu.py scratch/val.parquet scratch` to create `scratch/scored.json` with timings and per-image counts. Use a fresh directory for each run. The public results omit image pixels, model weights and raw predictions.
