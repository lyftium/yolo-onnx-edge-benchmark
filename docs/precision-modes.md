# Precision-mode comparison on 512 labelled COCO images (P1-4)

This document defines the unified precision-mode comparison protocol on the pinned
512-image COCO validation subset (`3,767` labelled objects, `320×320` letterbox,
`conf=0.25`, NMS `IoU=0.45`, greedy same-class match `IoU>=0.50`, 5,000 paired
image bootstrap resamples with `seed=42`).

## Paired detection comparison table (512 COCO images)

Generated deterministically from committed records on CPU with NumPy only via:

```sh
PYTHONPATH=src python -m yolo_edge_bench.precision_report --extra-records results/precision_modes_records.json --markdown
```

The rows below are the Linux x86_64 CPU re-measurement recorded in
[results/precision_modes_records.json](../results/precision_modes_records.json)
(ONNX Runtime CPU, 2 intra-op / 1 inter-op threads, rotated mode order per image).
The earlier Apple M1 Pro rows remain in [results/paired.json](../results/paired.json)
and are not mixed into these latency comparisons.

| precision_mode | matched | F1 [95% CI] | ΔF1 vs FP32 [95% CI] | ΔF1 vs PTQ mixed [95% CI] | p50 / p95 ms | model_bytes | hardware_label |
|---|---:|---|---|---|---|---:|---|
| `fp32` | 1,342 | 0.48282 [0.45751, 0.50918] | — | — | 13.255 / 16.466 | 10,575,986 | Linux x86_64 Intel Xeon CPU, 2 intra-op threads |
| `ptq_mixed_int8` | 1,173 | 0.44289 [0.41770, 0.47008] | -0.03993 [-0.05045, -0.02953] | — | 10.156 / 12.544 | 4,364,001 | Linux x86_64 Intel Xeon CPU, 2 intra-op threads |
| `ptq_full_int8` | 361 | 0.17461 [0.15470, 0.19713] | -0.30821 [-0.32941, -0.28750] | -0.26829 [-0.28922, -0.24854] | 8.262 / 10.154 | 3,061,426 | Linux x86_64 Intel Xeon CPU, 2 intra-op threads |
| `qat_mixed_int8` | — (unmeasured) | — (unmeasured) | — (unmeasured) | — (unmeasured) | — (unmeasured) | — | — (pending) |

- `model_bytes` is the serialized 320px ONNX size of each export from this run. Legacy `results/paired.json` rows did not record 320px ONNX byte sizes; `results/edge_benchmark.json` records 640px exports and is never copied here.
- `qat_mixed_int8` is explicitly marked `pending_measurement` (`null` in [`results/precision_modes.json`](../results/precision_modes.json)) until the QAT fine-tune and 512-image CPU pass are executed.
- Latency ratios (`p50_ratio`) are computed **only** when both modes share the exact same `hardware_label`.
- 99th percentile latency from the same per-image records (`numpy.percentile`, linear): `fp32` 17.474 ms, `ptq_mixed_int8` 13.934 ms, `ptq_full_int8` 11.281 ms.


## COCO-style AP and footprint on the same 512 images (Linux x86_64 CPU)

Separate untimed pass over the same exports, inputs, preprocessing and split
([results/precision_modes_map.json](../results/precision_modes_map.json)): `conf>=0.001`, per-class NMS `IoU=0.45`,
max `100` detections per image, greedy same-class matching, 101-point interpolation, mean over the `78` classes
with ground truth. This is AP on the 512-image subset at `320×320`, not the full COCO val2017 5k protocol.
Speedup is FP32 p50 divided by the mode p50, both from the timed pass above.

| precision_mode | mAP@50 | mAP@50-95 | p50 / p95 ms | size MB | speedup vs FP32 | dataset / split / n / seed / hardware / threads |
|---|---:|---:|---|---:|---:|---|
| `fp32` | 0.44116 | 0.30903 | 13.255 / 16.466 | 10.576 | 1.000× | public COCO val shard / 512 eval after 32 calibration / n=512 / seed=42 / Linux x86_64 Intel Xeon CPU / threads=2 |
| `ptq_mixed_int8` | 0.40985 | 0.28491 | 10.156 / 12.544 | 4.364 | 1.305× | public COCO val shard / 512 eval after 32 calibration / n=512 / seed=42 / Linux x86_64 Intel Xeon CPU / threads=2 |
| `ptq_full_int8` | 0.11061 | 0.08992 | 8.262 / 10.154 | 3.061 | 1.604× | public COCO val shard / 512 eval after 32 calibration / n=512 / seed=42 / Linux x86_64 Intel Xeon CPU / threads=2 |
| `qat_mixed_int8` | — (pending_measurement) | — (pending_measurement) | — (pending_measurement) | — | — | not run in this slot |

## Data separation & QAT recipe

- **Calibration:** first `32` rows of `val.parquet` (`SHA-256: dc7a465827eab75e825eb38c9993e6b04fcf918fc2f034504d5760aedfa71d7c`).
- **Evaluation:** next `512` distinct image IDs (`3,767` objects). Never used for QAT or KD training.
- **QAT / KD training:** COCO **train** split only (fixed deterministic subset, default `5,000` images, `seed=42`, canonical SHA-256 recorded in `qat_receipt.json`). `validate_split_disjointness` enforces zero overlap across train, calibration, and evaluation IDs.
- **Honest QAT labeling (`src/yolo_edge_bench/qat.py`):**
  - Emits `qat_mixed_int8` **only** when 8-bit STE fake-quantization observers were active during training on Conv2d/Linear modules outside the detection head (`model.23`), followed by FP32 ONNX export (verified `[1, 84, N]`) and identical mixed static QDQ PTQ (excluding the `108` `/model.23/` head nodes).
  - If fine-tuning runs without fake-quant observers (`--no-fake-quant`), the exported mode is honestly labeled `ptq_mixed_int8_finetuned`.

## Separate non-comparable blocks

The following benchmarks use different tasks, datasets, or hardware timers and are **intentionally excluded** from the 512-COCO detection table:

1. **Knowledge Distillation on Synthetic EO/IR Chips (`kd_classification_eoir`):**
   - Source: [`results/distillation_benchmark.json`](../results/distillation_benchmark.json)
   - Task: 6-class image classification on synthetic `32×32` EO/IR chips (`1,200` train / `600` test, `seed=42`), not COCO object detection.
   - Summary: `70.3×` parameter compression (`601,062 → 8,550`), `67.28×` ONNX size reduction (`2,347.9 KB → 34.9 KB`), `46.22×` ORT CPU p50 speedup (`1,641.88 µs → 35.52 µs`), teacher accuracy `0.7433` vs distilled student `0.6000` (`80.72%` retention).
2. **TensorRT FP32 vs FP16 on Tesla T4 (`tensorrt_t4`):**
   - Source: [`results/tensorrt.json`](../results/tensorrt.json)
   - Hardware & subset: Tesla T4 (`trt 10.13.3.9`), `64` COCO images, GPU timer — not comparable with CPU ONNX Runtime 512-image latency rows. No Jetson hardware is claimed or measured here.

## Reproduce

```sh
# 1. Rebuild precision_modes.json and Markdown table from committed records (CPU, NumPy only):
PYTHONPATH=src python -m yolo_edge_bench.precision_report --out results/precision_modes.json --markdown

# 2. Dry-run QAT and precision-mode runners (validates protocol without downloading or training):
PYTHONPATH=src python -m yolo_edge_bench.qat --dry-run
PYTHONPATH=src python -m yolo_edge_bench.precision_modes --dry-run
```
