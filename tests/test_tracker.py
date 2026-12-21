"""Unit tests for the constant-velocity Kalman + IoU edge multi-target tracker."""

from __future__ import annotations

from yolo_edge_bench.tracker import EdgeKalmanTracker, benchmark_tracker_occlusion


def test_kalman_tracker_coasts_through_short_occlusion_without_id_switch() -> None:
    tracker = EdgeKalmanTracker(iou_threshold=0.20, max_age=4, min_hits=1)
    first_id = None
    for frame in range(15):
        cx = 100.0 + 4.0 * frame
        cy = 100.0 + 2.0 * frame
        box = [cx - 20.0, cy - 15.0, cx + 20.0, cy + 15.0]
        # Drop detection for 2 frames in the middle
        dets = [] if frame in (7, 8) else [{"class_id": 0, "conf": 0.9, "xyxy": box}]
        tracks = tracker.update(dets)
        assert len(tracks) == 1
        if first_id is None:
            first_id = tracks[0]["track_id"]
        else:
            assert tracks[0]["track_id"] == first_id
        if frame in (7, 8):
            assert tracks[0]["coasting"] is True


def test_benchmark_tracker_occlusion_zero_id_switches() -> None:
    res = benchmark_tracker_occlusion(n_frames=60, n_targets=6, occlusion_start=24, occlusion_len=3)
    assert res["id_switches"] == 0
    assert res["track_recall"] == 1.0
    assert res["p50_ms"] < 5.0
