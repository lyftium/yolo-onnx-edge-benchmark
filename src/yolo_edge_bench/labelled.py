"""Paired COCO subset evaluation. Run in a scratch directory with pinned inputs."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .benchmark import box_iou, decode_yolo_detections

SHARD = "dc7a465827eab75e825eb38c9993e6b04fcf918fc2f034504d5760aedfa71d7c"
WEIGHTS = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
SIZE = 320
CALIBRATION = 32
EVALUATION = 512
MODES = ("fp32", "full_int8", "mixed_int8")


def counts(detections, classes, boxes):
    """Greedy one-to-one same-class assignment in descending confidence order."""
    if len(classes) != len(boxes):
        raise ValueError("Unpaired labels")
    remaining = set(range(len(classes)))
    for det in sorted(detections, key=lambda d: -d["conf"]):
        choices = [
            (box_iou(det["xyxy"], boxes[i]), i) for i in remaining if classes[i] == det["class_id"]
        ]
        overlap, index = max(choices, default=(0, -1))
        if overlap >= 0.5:
            remaining.remove(index)
    tp = len(classes) - len(remaining)
    return [tp, len(detections) - tp, len(remaining)]


def prepare(row):
    import cv2

    image = cv2.imdecode(
        np.frombuffer(row["image"]["bytes"], np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    h, w = image.shape[:2]
    if (h, w) != (row["height"], row["width"]):
        raise ValueError("Image size mismatch")
    ratio = SIZE / max(w, h)
    rw, rh = round(w * ratio), round(h * ratio)
    x, y = (SIZE - rw) // 2, (SIZE - rh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    canvas[y : y + rh, x : x + rw] = cv2.resize(image, (rw, rh))
    arr = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    labels = row["objects"]
    boxes = np.array(labels["bbox"], dtype=float).reshape(-1, 4)
    if not np.all(boxes[:, 2:] >= boxes[:, :2]):
        raise ValueError("Expected xyxy coordinates")
    return arr, labels["category"], boxes * [rw / w, rh / h, rw / w, rh / h] + [x, y, x, y]


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected input {path}")


def main():
    import onnx
    import onnxruntime as ort
    import pyarrow.parquet as pq
    import torch
    import ultralytics
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    verify(Path("val.parquet"), SHARD)
    verify(Path("yolo11n.pt"), WEIGHTS)
    torch.set_num_threads(2)
    batches = pq.ParquetFile("val.parquet").iter_batches(batch_size=32)

    def rows():
        for batch in batches:
            yield from batch.to_pylist()

    source = rows()
    calibration = [next(source) for _ in range(CALIBRATION)]
    samples = [prepare(row)[0] for row in calibration]
    ids = [row["image_id"] for row in calibration]
    seen = set(ids)
    if len(seen) != CALIBRATION:
        raise ValueError("Duplicate calibration image")
    fp = ultralytics.YOLO("yolo11n.pt").export(
        format="onnx", imgsz=SIZE, opset=17, simplify=False, dynamic=False, device="cpu"
    )
    graph = onnx.load(fp).graph
    key = graph.input[0].name
    head = [n.name for n in graph.node if "/model.23/" in n.name]
    if not head:
        raise ValueError("Missing detection head")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.samples = iter(samples)

        def get_next(self):
            arr = next(self.samples, None)
            return None if arr is None else {key: arr}

    paths = [fp, "full.onnx", "mixed.onnx"]
    for path, exclude in zip(paths[1:], ([], head), strict=True):
        quantize_static(
            fp,
            path,
            Reader(),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=exclude,
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sessions = [
        ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]) for path in paths
    ]
    for sess in sessions:
        for arr in samples[:5]:
            sess.run(None, {key: arr})
    records = []
    for i in range(EVALUATION):
        row = next(source)
        uid = row["image_id"]
        if uid in seen:
            raise ValueError("Image overlap")
        seen.add(uid)
        arr, classes, boxes = prepare(row)
        record = {"image_id": uid, "objects": len(classes)}
        for j in range(3):
            k = (i + j) % 3
            t = time.perf_counter()
            raw = sessions[k].run(None, {key: arr})[0]
            ms = (time.perf_counter() - t) * 1000
            if raw.shape[1] != 84 or not np.isfinite(raw).all():
                raise ValueError("Invalid output")
            det = decode_yolo_detections(raw, conf_thresh=0.25, iou_thresh=0.45)
            record[MODES[k]] = {"counts": counts(det, classes, boxes), "ms": round(ms, 4)}
        records.append(record)
        if len(records) % 64 == 0:
            print(len(records), flush=True)
    data = {
        "shard_sha256": SHARD,
        "weights_sha256": WEIGHTS,
        "calibration_ids": ids,
        "platform": platform.system() + " " + platform.machine(),
        "onnxruntime": ort.__version__,
        "onnx": onnx.__version__,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "head_exclusions": len(head),
        "records": records,
    }
    Path("paired.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
