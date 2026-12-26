# The cost of quantizing a detector

How much detection quality would we give up for faster CPU inference? I ran three exports of the same YOLO11n checkpoint on the same 512 labelled images. At a fixed confidence threshold of 0.25, I would keep FP32 when missed objects matter most. Mixed precision is a candidate when median latency must stay below 15 ms on this machine. Its 95th percentile still exceeds 35 ms.

| ONNX Runtime CPU | Matched | Unmatched predictions | Missed | Precision | Recall | F1 | Median / p95 ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1,341 | 450 | 2,426 | 74.87% | 35.60% | 48.25% | 23.03 / 52.89 | 161.682 |
| INT8, FP32 head | 1,166 | 362 | 2,601 | 76.31% | 30.95% | 44.04% | 14.76 / 35.94 | 80.697 |
| Full INT8 | 343 | 3 | 3,424 | 99.13% | 9.11% | 16.68% | 11.06 / 25.61 | 60.256 |

Full INT8 returned only 346 predictions for 3,767 labelled objects. A precision-only dashboard would favor this export even though it missed more than nine in ten annotations. The mixed export recovered 823 matches relative to full INT8, but still matched 175 fewer objects than FP32.

## How much uncertainty is there?

I resampled whole images with replacement 5,000 times, using the same indices for all three exports and recomputing pooled F1 each time. Relative to FP32, the mixed model lost 4.21 F1 points (95% percentile interval −5.27 to −3.19). Full INT8 lost 31.58 points (−33.70 to −29.50). These intervals describe resampling variation within this subset. They exclude variation across calibration sets, hardware and scenes.

[Per-image counts and timings](../results/paired.json) · [Summary](../results/paired_summary.json) · [Evaluation code](../src/yolo_edge_bench/labelled.py) · [Report code](../src/yolo_edge_bench/paired_report.py)

## Protocol

- I used the first validation shard of [detection-datasets/coco](https://huggingface.co/datasets/detection-datasets/coco). The first 32 rows calibrate both INT8 exports. The next 512 distinct image IDs form a fixed convenience sample. Calibration IDs are excluded from scoring.
- Input is RGB letterboxed to 320 × 320. The exported ONNX graph uses opset 17. Both quantized exports use static MinMax QDQ with unsigned activations and signed weights. Mixed precision excludes 108 exported nodes under the detection head. This is a separate experiment from the original 640-pixel single-image check.
- I applied class-aware non-maximum suppression at IoU 0.45, then matched predictions in descending confidence order to one unused same-class label at IoU ≥ 0.50. Counts are pooled across classes. This is a single operating point. The evaluation does not compute COCO AP or apply official crowd-ignore rules.
- The [annotation check](../src/yolo_edge_bench/check_labels.py) reconciled all 3,721 boxes in the [Ultralytics conversion](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip) by image, class and normalized coordinates within 0.0001. The parquet shard contained 46 additional labels. I retained all 3,767 and made no assumptions about why the conversions differ. Both conversions originate from COCO and cannot independently validate annotation quality.
- Apple M1 Pro, CPU only, two intra-op threads, one inter-op thread, five warmups per export, one timed inference per image per export. I rotated the execution order by image. The timer covers the session call only. Loading, preprocessing, decoding and scoring are excluded. Absolute times depend on host load.
- For a deployment decision, test several calibration seeds, choose a threshold per export on a separate tuning set and repeat on a held-out domain with end-to-end latency measurements. These natural images establish no accuracy claim for aircraft drawings.

## Reproduce the scores without a GPU

Run from the repository root with Python 3.11 and NumPy installed.

```sh
PYTHONPATH=src python -m yolo_edge_bench.paired_report
```

To rerun inference, use a new environment. The inputs are public downloads and the script verifies their SHA-256 digests. The recorded run used Python 3.11.3, PyTorch 2.14.1, NumPy 2.4.6, OpenCV 5.1.0, PyArrow 19.0.1, ONNX 1.17.0, ONNX Runtime 1.31.0 and Ultralytics 8.4.188.

```sh
python -m pip install -e '.[bench]' pyarrow ml_dtypes
mkdir -p scratch && cd scratch
curl -fL 'https://huggingface.co/datasets/detection-datasets/coco/resolve/main/data/val-00000-of-00002-c4f2e391ee4aba11.parquet?download=true' -o val.parquet
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o yolo11n.pt
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip -o labels.zip
python -m yolo_edge_bench.check_labels
python -m yolo_edge_bench.labelled
python -c 'import json; from yolo_edge_bench.paired_report import summarize; print(summarize(json.load(open("paired.json"))))'
```
