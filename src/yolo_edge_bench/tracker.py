"""Lightweight constant-velocity Kalman + IoU multi-target tracker for edge Detect+Track benchmarks."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from yolo_edge_bench.benchmark import box_iou, summarize_latencies


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    w = max(1.0, float(box[2]) - float(box[0]))
    h = max(1.0, float(box[3]) - float(box[1]))
    cx = float(box[0]) + w / 2.0
    cy = float(box[1]) + h / 2.0
    return np.array([cx, cy, w, h], dtype=np.float64)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float64)


@dataclass
class Track:
    """Single 2D constant-velocity Kalman track: state = [cx, cy, w, h, vx, vy]."""

    track_id: int
    class_id: int
    x: np.ndarray  # (6,)
    P: np.ndarray  # (6, 6)
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    history: list[list[float]] = field(default_factory=list)

    @property
    def xyxy(self) -> np.ndarray:
        return _cxcywh_to_xyxy(self.x[:4])


class EdgeKalmanTracker:
    """Constant-velocity Kalman filter + greedy IoU association for edge tracking."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.25,
        max_age: int = 5,
        min_hits: int = 1,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self._next_id = 1
        self.tracks: list[Track] = []

        # Constant-velocity transition (dt = 1 frame)
        self._F = np.eye(6, dtype=np.float64)
        self._F[0, 4] = 1.0
        self._F[1, 5] = 1.0
        self._H = np.zeros((4, 6), dtype=np.float64)
        self._H[:4, :4] = np.eye(4, dtype=np.float64)
        self._Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.25, 0.25])
        self._R = np.diag([4.0, 4.0, 6.0, 6.0])

    def _predict_track(self, trk: Track) -> None:
        trk.x = self._F @ trk.x
        trk.x[2] = max(1.0, trk.x[2])
        trk.x[3] = max(1.0, trk.x[3])
        trk.P = self._F @ trk.P @ self._F.T + self._Q
        trk.age += 1
        trk.time_since_update += 1

    def _update_track(self, trk: Track, z: np.ndarray) -> None:
        y = z - self._H @ trk.x
        S = self._H @ trk.P @ self._H.T + self._R
        K = trk.P @ self._H.T @ np.linalg.inv(S)
        trk.x = trk.x + K @ y
        trk.x[2] = max(1.0, trk.x[2])
        trk.x[3] = max(1.0, trk.x[3])
        trk.P = (np.eye(6) - K @ self._H) @ trk.P
        trk.hits += 1
        trk.time_since_update = 0

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Predict existing tracks, associate detections by class+IoU, and return active tracks."""
        for trk in self.tracks:
            self._predict_track(trk)

        pairs: list[tuple[float, int, int]] = []
        for t_idx, trk in enumerate(self.tracks):
            t_box = trk.xyxy
            for d_idx, det in enumerate(detections):
                if int(det.get("class_id", 0)) != trk.class_id:
                    continue
                iou = box_iou(t_box, np.asarray(det["xyxy"], dtype=np.float64))
                if iou >= self.iou_threshold:
                    pairs.append((iou, t_idx, d_idx))
        pairs.sort(key=lambda item: item[0], reverse=True)

        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for _iou, t_idx, d_idx in pairs:
            if t_idx in matched_t or d_idx in matched_d:
                continue
            matched_t.add(t_idx)
            matched_d.add(d_idx)
            z = _xyxy_to_cxcywh(np.asarray(detections[d_idx]["xyxy"], dtype=np.float64))
            self._update_track(self.tracks[t_idx], z)

        for d_idx, det in enumerate(detections):
            if d_idx in matched_d:
                continue
            z = _xyxy_to_cxcywh(np.asarray(det["xyxy"], dtype=np.float64))
            x0 = np.array([z[0], z[1], z[2], z[3], 0.0, 0.0], dtype=np.float64)
            P0 = np.diag([10.0, 10.0, 10.0, 10.0, 25.0, 25.0])
            self.tracks.append(
                Track(
                    track_id=self._next_id,
                    class_id=int(det.get("class_id", 0)),
                    x=x0,
                    P=P0,
                )
            )
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        active: list[dict[str, Any]] = []
        for trk in self.tracks:
            if trk.hits >= self.min_hits:
                active.append(
                    {
                        "track_id": trk.track_id,
                        "class_id": trk.class_id,
                        "xyxy": [round(float(v), 2) for v in trk.xyxy.tolist()],
                        "coasting": trk.time_since_update > 0,
                    }
                )
        return active


def benchmark_tracker_occlusion(
    *,
    n_frames: int = 60,
    n_targets: int = 6,
    occlusion_start: int = 24,
    occlusion_len: int = 3,
) -> dict[str, Any]:
    """Benchmark constant-velocity Kalman+IoU tracker latency & ID stability through occlusion."""
    rng = np.random.default_rng(7)
    tracker = EdgeKalmanTracker(iou_threshold=0.20, max_age=5, min_hits=1)

    # Deterministic moving targets in 640x640 frame
    targets = []
    for i in range(n_targets):
        targets.append(
            {
                "gt_id": i + 1,
                "class_id": i % 2,
                "cx": 70.0 + i * 75.0,
                "cy": 90.0 + (i % 3) * 140.0,
                "w": 46.0,
                "h": 34.0,
                "vx": 3.5 if i % 2 == 0 else -2.8,
                "vy": 1.8 if i < 3 else -1.5,
            }
        )

    gt_to_trk: dict[int, int] = {}
    id_switches = 0
    matched_frames = 0
    total_visible_gt = 0
    lat_ms: list[float] = []

    for frame in range(n_frames):
        dets: list[dict[str, Any]] = []
        visible_gt: list[tuple[int, np.ndarray]] = []
        for t in targets:
            cx = t["cx"] + t["vx"] * frame
            cy = t["cy"] + t["vy"] * frame
            box = np.array(
                [cx - t["w"] / 2.0, cy - t["h"] / 2.0, cx + t["w"] / 2.0, cy + t["h"] / 2.0],
                dtype=np.float64,
            )
            # Simulate a 3-frame detection dropout on target 1 & 2 to verify Kalman coasting
            occluded = (
                t["gt_id"] in (1, 2)
                and occlusion_start <= frame < occlusion_start + occlusion_len
            )
            if not occluded:
                noisy = box + rng.normal(0.0, 0.8, size=4)
                dets.append({"class_id": t["class_id"], "conf": 0.85, "xyxy": noisy.tolist()})
                visible_gt.append((t["gt_id"], box))

        t0 = time.perf_counter()
        tracks = tracker.update(dets)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        for gt_id, gt_box in visible_gt:
            total_visible_gt += 1
            best_iou, best_tid = 0.0, -1
            for trk in tracks:
                iou = box_iou(gt_box, np.asarray(trk["xyxy"], dtype=np.float64))
                if iou > best_iou:
                    best_iou, best_tid = iou, int(trk["track_id"])
            if best_iou >= 0.50:
                matched_frames += 1
                if gt_id in gt_to_trk and gt_to_trk[gt_id] != best_tid:
                    id_switches += 1
                gt_to_trk[gt_id] = best_tid

    stats = summarize_latencies(lat_ms)
    return {
        "n_frames": n_frames,
        "n_targets": n_targets,
        "occlusion_frames": occlusion_len,
        "id_switches": id_switches,
        "track_recall": round(matched_frames / max(1, total_visible_gt), 4),
        "p50_ms": stats["p50_ms"],
        "p95_ms": stats["p95_ms"],
        "mean_ms": stats["mean_ms"],
    }
