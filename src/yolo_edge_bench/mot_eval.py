"""Public MOT17 sequence eval for the existing EdgeKalmanTracker.

Runs the constant-velocity Kalman + IoU tracker on MOTChallenge public
detections and scores IDF1 / ID switches against public train-split GT.
This is a pedestrian MOT association check, not a production tracker score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from yolo_edge_bench.benchmark import summarize_latencies
from yolo_edge_bench.mot_metrics import mot_xywh_to_xyxy, score_mot_sequence, xyxy_to_mot_xywh
from yolo_edge_bench.tracker import EdgeKalmanTracker

MOT17_LABELS_URL = "https://motchallenge.net/data/MOT17Labels.zip"
DEFAULT_SEQUENCE = "MOT17-09-FRCNN"
DEFAULT_SPLIT = "train"
FROZEN_SEQ_LENGTH = 525
GT_PEDESTRIAN_CLASS = 1
GT_CONSIDER_FLAG = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_seqinfo(path: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("[") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        info[key.strip()] = value.strip()
    return info


def load_mot_gt(path: Path) -> dict[int, list[dict[str, Any]]]:
    """Load MOT GT, keeping pedestrian rows with the MOTChallenge consider flag."""
    frames: dict[int, list[dict[str, Any]]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 8:
            raise ValueError(f"GT row has {len(parts)} fields, expected >= 8: {raw}")
        frame = int(float(parts[0]))
        track_id = int(float(parts[1]))
        conf = int(float(parts[6]))
        class_id = int(float(parts[7]))
        if class_id != GT_PEDESTRIAN_CLASS or conf != GT_CONSIDER_FLAG:
            continue
        xyxy = mot_xywh_to_xyxy([float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])])
        frames.setdefault(frame, []).append({"id": track_id, "xyxy": xyxy})
    return frames


def load_mot_detections(path: Path, *, conf_threshold: float = 0.0) -> dict[int, list[dict[str, Any]]]:
    """Load MOT public detections. MOT17 det.txt rows have 7 comma-separated fields."""
    frames: dict[int, list[dict[str, Any]]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 7:
            raise ValueError(f"det row has {len(parts)} fields, expected >= 7: {raw}")
        conf = float(parts[6])
        if conf < conf_threshold:
            continue
        frame = int(float(parts[0]))
        xyxy = mot_xywh_to_xyxy([float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])])
        frames.setdefault(frame, []).append(
            {"class_id": 0, "conf": conf, "xyxy": xyxy.tolist()}
        )
    return frames


def download_mot17_labels(dest_dir: Path, *, url: str = MOT17_LABELS_URL) -> Path:
    """Download and extract the official MOT17 labels archive."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "MOT17Labels.zip"
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dest_dir)
    return zip_path


def resolve_sequence_dir(
    labels_root: Path,
    *,
    split: str = DEFAULT_SPLIT,
    sequence: str = DEFAULT_SEQUENCE,
) -> Path:
    candidates = [
        labels_root / split / sequence,
        labels_root / sequence,
    ]
    for path in candidates:
        if (path / "gt" / "gt.txt").is_file() and (path / "det" / "det.txt").is_file():
            return path
    raise FileNotFoundError(
        f"Could not find {sequence} GT+det under {labels_root} (split={split})"
    )


def run_tracker_on_detections(
    detections: dict[int, list[dict[str, Any]]],
    *,
    n_frames: int,
    iou_threshold: float = 0.25,
    max_age: int = 5,
    min_hits: int = 1,
) -> tuple[dict[int, list[dict[str, Any]]], list[float]]:
    tracker = EdgeKalmanTracker(
        iou_threshold=iou_threshold,
        max_age=max_age,
        min_hits=min_hits,
    )
    hyp_frames: dict[int, list[dict[str, Any]]] = {}
    lat_ms: list[float] = []
    for frame in range(1, n_frames + 1):
        dets = detections.get(frame, [])
        t0 = time.perf_counter()
        tracks = tracker.update(dets)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        hyp_frames[frame] = [
            {
                "id": int(trk["track_id"]),
                "xyxy": trk["xyxy"],
                "xywh": xyxy_to_mot_xywh(trk["xyxy"]),
            }
            for trk in tracks
        ]
    return hyp_frames, lat_ms


def evaluate_mot17_sequence(
    labels_root: Path,
    *,
    split: str = DEFAULT_SPLIT,
    sequence: str = DEFAULT_SEQUENCE,
    labels_zip: Path | None = None,
    warmup: bool = True,
) -> dict[str, Any]:
    seq_dir = resolve_sequence_dir(labels_root, split=split, sequence=sequence)
    if labels_zip is None:
        candidate = labels_root / "MOT17Labels.zip"
        if candidate.is_file():
            labels_zip = candidate
    seqinfo = parse_seqinfo(seq_dir / "seqinfo.ini")
    n_frames = int(seqinfo["seqLength"])
    gt_path = seq_dir / "gt" / "gt.txt"
    det_path = seq_dir / "det" / "det.txt"
    gt_frames = load_mot_gt(gt_path)
    detections = load_mot_detections(det_path, conf_threshold=0.0)

    if warmup:
        run_tracker_on_detections(detections, n_frames=n_frames)

    hyp_frames, lat_ms = run_tracker_on_detections(detections, n_frames=n_frames)
    metrics = score_mot_sequence(gt_frames, hyp_frames, n_frames=n_frames, iou_threshold=0.50)
    latency = summarize_latencies(lat_ms)
    n_detections = sum(len(v) for v in detections.values())
    receipt: dict[str, Any] = {
        "schema": "lyftium.public_mot_eval.v1",
        "dataset": "MOT17",
        "source_url": MOT17_LABELS_URL,
        "license": "CC BY-NC-SA 3.0",
        "split": split,
        "sequence": sequence,
        "detector": "MOT17 public Faster R-CNN detections",
        "tracker": "EdgeKalmanTracker",
        "tracker_params": {"iou_threshold": 0.25, "max_age": 5, "min_hits": 1},
        "gt_filter": {"class": GT_PEDESTRIAN_CLASS, "conf": GT_CONSIDER_FLAG},
        "match_iou": 0.50,
        "n_frames": n_frames,
        "n_detections": n_detections,
        "seqinfo": seqinfo,
        "files": {
            "gt_sha256": sha256_file(gt_path),
            "det_sha256": sha256_file(det_path),
            "seqinfo_sha256": sha256_file(seq_dir / "seqinfo.ini"),
        },
        "metrics": metrics,
        "latency_ms": {
            "p50_ms": latency["p50_ms"],
            "p95_ms": latency["p95_ms"],
            "mean_ms": latency["mean_ms"],
            "n_iters": latency["n_iters"],
            "warmup_passes": 1 if warmup else 0,
        },
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
        },
        "limits": [
            "Public MOT17 train sequence with public FRCNN detections, not YOLO detections.",
            "Not drone tracking, not multi-sensor fusion, not a production tracker score.",
            "Not the MOT17 test leaderboard; test GT is not public.",
            "Not the synthetic 2D Kalman occlusion bench already published in this repo.",
        ],
    }
    if labels_zip is not None and labels_zip.is_file():
        receipt["files"]["labels_zip_sha256"] = sha256_file(labels_zip)
    if sequence == DEFAULT_SEQUENCE and n_frames != FROZEN_SEQ_LENGTH:
        raise ValueError(f"{sequence} seqLength {n_frames} != frozen {FROZEN_SEQ_LENGTH}")
    if metrics["n_gt_boxes"] <= 0:
        raise ValueError("evaluated GT boxes must be > 0")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", type=Path, default=None)
    parser.add_argument("--download-dir", type=Path, default=Path("artifacts/mot17-labels"))
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--sequence", default=DEFAULT_SEQUENCE)
    parser.add_argument("--out", type=Path, default=Path("results/mot17_09_frcnn_tracker.json"))
    args = parser.parse_args(argv)

    labels_zip: Path | None = None
    labels_root = args.labels_root
    if labels_root is None:
        labels_zip = download_mot17_labels(args.download_dir)
        labels_root = args.download_dir

    receipt = evaluate_mot17_sequence(
        labels_root,
        split=args.split,
        sequence=args.sequence,
        labels_zip=labels_zip,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
