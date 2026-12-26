# Would this detector keep up with a 60 Hz camera?

The mixed export finished inference and filtering within 16.67 ms on **495 of 512** images. FP32 missed that deadline on every image but found 175 more labelled objects in total. I would retain FP32 for offline inspection and test the mixed model on real camera input before using it for live review.

| CPU export | Median | p95 | p99 | Within 33.33 ms | Within 16.67 ms | Matched / 3,767 |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 22.54 ms | 25.33 ms | 31.707 ms | 507 | 0 | 1,341 |
| Mixed INT8 | 14.99 ms | 16.22 ms | 19.428 ms | 511 | 495 | 1,166 |

[Native detector](../cpp/detect.cpp) · [Per-image records and model hashes](../results/native_cpu.json) · [Python reference](paired-coco.md)

The C++17 process keeps one ONNX Runtime 1.22.0 session alive per export. I used two intra-op threads on an Apple M1 Pro CPU, five warmups and one pass over the same 512 COCO images at 320 × 320. The two workers take turns, switching order on successive images.

The clock starts after the input tensor arrives and stops after class-aware non-maximum suppression. It excludes preprocessing, transport, serialization and scoring. This measures part of the frame budget. Sustained camera throughput and performance on embedded hardware remain untested.

All 1,024 image and export pairs reproduced the Python run's counts of matched, extra and missed detections. Equal counts can hide differences in coordinates and confidence. The earlier Python experiment used a different runtime version and timer boundary, so the timings cannot establish a language speedup.

## Reproduce

Run `python cpp/report.py` for the summary without weights. For inference, follow the [paired setup](paired-coco.md) through the labelled evaluation to generate the exports in scratch. Extract the matching [ONNX Runtime SDK](https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0) and run from the repository root.

```sh
export ORT=/path/to/extracted/onnxruntime
sh cpp/build.sh
python cpp/replay.py scratch
python cpp/report.py
```

The runner accepts a stream of native-endian FP32 tensors with shape 1 × 3 × 320 × 320 and returns one JSON array per image. Its first element is elapsed milliseconds, followed by boxes in class, confidence, left, top, right, bottom order. Confidence threshold is 0.25 and suppression IoU is 0.45. The optional ONNX Runtime TensorRT provider path disables CPU fallback and requires a compatible GPU build.
