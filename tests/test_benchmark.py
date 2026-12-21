"""Deterministic unit tests for latency stats, YOLO decoding, and box-IoU parity."""

from __future__ import annotations

import numpy as np
import pytest

from yolo_edge_bench.benchmark import (
    box_iou,
    cosine_similarity,
    decode_yolo_detections,
    detection_parity,
    summarize_latencies,
)


def test_summarize_latencies_computes_percentiles_and_fps() -> None:
    stats = summarize_latencies([10.0, 20.0, 20.0, 40.0])
    assert stats["n_iters"] == 4
    assert stats["p50_ms"] == 20.0
    assert stats["fps_p50"] == 50.0
    assert stats["p95_ms"] >= stats["p50_ms"]
    with pytest.raises(ValueError):
        summarize_latencies([])


def test_cosine_similarity_and_box_iou() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(a, a * 2.0) == pytest.approx(1.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)
    assert box_iou(np.array([0, 0, 10, 10]), np.array([0, 0, 10, 10])) == pytest.approx(1.0)
    assert box_iou(np.array([0, 0, 10, 10]), np.array([20, 20, 30, 30])) == pytest.approx(0.0)
    assert box_iou(np.array([0, 0, 10, 10]), np.array([5, 0, 15, 10])) == pytest.approx(1.0 / 3.0)


def test_decode_yolo_detections_applies_nms_and_class_separation() -> None:
    # Shape [1, 6, 3]: 4 xywh + 2 classes, 3 anchor proposals
    raw = np.zeros((1, 6, 3), dtype=np.float32)
    # Proposal 0: class 0 high conf box at (100, 100, 40, 40)
    raw[0, :4, 0] = [100.0, 100.0, 40.0, 40.0]
    raw[0, 4, 0] = 0.90
    # Proposal 1: overlapping duplicate class 0 box -> should be suppressed by NMS
    raw[0, :4, 1] = [102.0, 101.0, 40.0, 40.0]
    raw[0, 4, 1] = 0.75
    # Proposal 2: same box but class 1 -> should survive class-aware NMS
    raw[0, :4, 2] = [100.0, 100.0, 40.0, 40.0]
    raw[0, 5, 2] = 0.60

    dets = decode_yolo_detections(raw, conf_thresh=0.25, iou_thresh=0.45)
    assert len(dets) == 2
    assert [d["class_id"] for d in dets] == [0, 1]
    assert dets[0]["xyxy"] == [80.0, 80.0, 120.0, 120.0]


def test_detection_parity_measures_recall_and_mean_iou() -> None:
    ref = [
        {"class_id": 0, "conf": 0.9, "xyxy": [0.0, 0.0, 100.0, 100.0]},
        {"class_id": 2, "conf": 0.8, "xyxy": [200.0, 200.0, 300.0, 300.0]},
    ]
    cand = [
        {"class_id": 0, "conf": 0.88, "xyxy": [2.0, 0.0, 100.0, 100.0]},
    ]
    parity = detection_parity(ref, cand, iou_match_thresh=0.50)
    assert parity["ref_count"] == 2
    assert parity["cand_count"] == 1
    assert parity["matched_count"] == 1
    assert parity["recall_vs_ref"] == 0.5
    assert parity["mean_matched_iou"] == pytest.approx(0.98, abs=0.01)
