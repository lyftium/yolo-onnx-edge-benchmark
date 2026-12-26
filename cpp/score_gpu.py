"""Score GPU tensors locally against the original labelled shard."""

import json
import hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from yolo_edge_bench.labelled import (
    SHARD,
    verify,
    prepare,
    counts,
    decode_yolo_detections,
)


def score(source, folder, output):
    verify(source, SHARD)
    report = json.loads((folder / "timings.json").read_text())
    ref = json.loads(Path("results/paired.json").read_text())
    batches = pq.ParquetFile(source).iter_batches(batch_size=32)
    rows = (row for batch in batches for row in batch.to_pylist())
    for uid in ref["calibration_ids"]:
        if next(rows)["image_id"] != uid:
            raise ValueError("Calibration mismatch")
    if report["ids"] != [row["image_id"] for row in ref["records"][:64]]:
        raise ValueError("Expected the first 64 evaluation images")
    labels = []
    pixels = hashlib.sha256()
    for uid in report["ids"]:
        row = next(rows)
        if row["image_id"] != uid:
            raise ValueError("Source image mismatch")
        image, classes, boxes = prepare(row)
        pixels.update((image * 255).round().astype(np.uint8).tobytes())
        labels.append((classes, boxes))
    if "pixels_sha256" in report and pixels.hexdigest() != report["pixels_sha256"]:
        raise ValueError("Input pixels differ from reference")
    report["counts"] = {}
    for name in ("fp32", "fp16_allowed"):
        times = np.array(report["runs"][name])
        raw = np.load(folder / (name + ".npy"), allow_pickle=False)
        if raw.shape != (64, 84, 2100) or not np.isfinite(raw).all():
            raise ValueError("Invalid output")
        if times.shape != (320,) or not np.isfinite(times).all() or times.min() <= 0:
            raise ValueError("Invalid latency")
        result = [
            counts(decode_yolo_detections(x), cls, boxes)
            for x, (cls, boxes) in zip(raw, labels, strict=True)
        ]
        report["counts"][name] = result
        print(name, np.percentile(times, [50, 95]), np.sum(result, axis=0))
    with output.open("x") as f:
        f.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    score(args.source, args.folder, args.folder / "scored.json")
