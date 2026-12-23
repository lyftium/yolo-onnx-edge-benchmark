"""Run native inference on the same labelled images as the Python benchmark."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from subprocess import PIPE, Popen

import pyarrow.parquet as pq
from yolo_edge_bench.labelled import SHARD, counts, prepare, verify


def predict(proc, tensor):
    proc.stdin.write(tensor.tobytes())
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Native detector stopped before returning predictions")
    ms, *boxes = json.loads(line)
    return round(ms, 4), [
        dict(class_id=c, conf=round(s, 4), xyxy=[round(v, 2) for v in coords])
        for c, s, *coords in boxes
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--provider", choices=["cpu", "trt"], default="cpu")
    args = parser.parse_args()
    source = args.folder / "val.parquet"
    verify(source, SHARD)
    reference = json.loads(Path("results/paired.json").read_text())
    files = {"fp32": "yolo11n.onnx", "mixed_int8": "mixed.onnx"}
    report = {"provider": args.provider, "sha256": {}, "records": []}
    batches = pq.ParquetFile(source).iter_batches(batch_size=32)
    rows = (row for batch in batches for row in batch.to_pylist())
    with ExitStack() as stack:
        workers = {}
        for key, name in files.items():
            path = args.folder / name
            report["sha256"][key] = hashlib.sha256(path.read_bytes()).hexdigest()
            workers[key] = stack.enter_context(
                Popen(
                    ["build/detect", str(path), args.provider], stdin=PIPE, stdout=PIPE
                )
            )
        for i, uid in enumerate(reference["calibration_ids"]):
            row = next(rows)
            if row["image_id"] != uid:
                raise ValueError("Calibration mismatch")
            if i < 5:
                for worker in workers.values():
                    predict(worker, prepare(row)[0])
        for i, ref in enumerate(reference["records"]):
            row = next(rows)
            if row["image_id"] != ref["image_id"]:
                raise ValueError("Evaluation mismatch")
            tensor, classes, boxes = prepare(row)
            record = {"image_id": row["image_id"]}
            for key in list(workers)[:: 1 if i % 2 else -1]:
                ms, det = predict(workers[key], tensor)
                record[key] = {"ms": ms, "counts": counts(det, classes, boxes)}
            report["records"].append(record)
    if any(p.returncode for p in workers.values()):
        raise RuntimeError("Native worker failed")
    Path(f"results/native_{args.provider}.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
