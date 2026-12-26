# Precision-mode comparison on 512 labelled COCO images (P1-4)

This document defines the unified precision-mode comparison protocol on the pinned
512-image COCO validation subset (`3,767` labelled objects, `320×320` letterbox,
`conf=0.25`, NMS `IoU=0.45`, greedy same-class match `IoU>=0.50`, 5,000 paired
image bootstrap resamples with `seed=42`).

## Paired detection comparison table (512 COCO images)

Generated deterministically from committed records on CPU with NumPy only via:

```sh
PYTHONPATH=src python -m yolo_edge_bench.precision_report --markdown
```

| precision_mode | matched | F1 [95% CI] | ΔF1 vs FP32 [95% CI] | ΔF1 vs PTQ mixed [95% CI] | p50 / p95 ms | model_bytes | hardware_label |
|---|---:|---|---|---|---|---:|---|
| `fp32` | 1,341 | 0.48255 [0.45709, 0.50890] | — | — | 23.034 / 52.886 | — | Apple M1 Pro CPU, 2 intra-op threads |
| `ptq_mixed_int8` | 1,166 | 0.44042 [0.41476, 0.46784] | -0.04213 [-0.05269, -0.03193] | — | 14.762 / 35.941 | — | Apple M1 Pro CPU, 2 intra-op threads |
| `ptq_full_int8` | 343 | 0.16679 [0.14661, 0.18859] | -0.31576 [-0.33699, -0.29502] | -0.27363 [-0.29377, -0.25353] | 11.061 / 25.611 | — | Apple M1 Pro CPU, 2 intra-op threads |
| `qat_mixed_int8` | — (unmeasured) | — (unmeasured) | — (unmeasured) | — (unmeasured) | — (unmeasured) | — | — (pending) |

- `model_bytes` is `null` (`—`) for legacy `results/paired.json` rows because the original run did not record 320px ONNX byte sizes; `results/edge_benchmark.json` records 640px exports and is never copied here.
- `qat_mixed_int8` is explicitly marked `pending_measurement` (`null` in [`results/precision_modes.json`](../results/precision_modes.json)) until the QAT fine-tune and 512-image CPU pass are executed.
- Latency ratios (`p50_ratio`) are computed **only** when both modes share the exact same `hardware_label`.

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
