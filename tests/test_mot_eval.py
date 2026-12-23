"""Unit tests for MOTChallenge metrics and the public MOT eval helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from yolo_edge_bench.mot_eval import load_mot_detections, load_mot_gt, parse_seqinfo
from yolo_edge_bench.mot_metrics import (
    linear_sum_assignment_max,
    match_frame,
    mot_xywh_to_xyxy,
    score_mot_sequence,
    xyxy_to_mot_xywh,
)


def test_mot_box_roundtrip() -> None:
    xyxy = mot_xywh_to_xyxy([10.0, 20.0, 30.0, 40.0])
    assert xyxy.tolist() == [10.0, 20.0, 40.0, 60.0]
    assert xyxy_to_mot_xywh(xyxy) == [10.0, 20.0, 30.0, 40.0]


def test_hungarian_prefers_higher_score_pairs() -> None:
    scores = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float64)
    pairs = set(linear_sum_assignment_max(scores))
    assert pairs == {(0, 1), (1, 0)}


def test_match_frame_respects_iou_gate() -> None:
    gt = [np.array([0.0, 0.0, 10.0, 10.0])]
    hyp = [np.array([20.0, 20.0, 30.0, 30.0])]
    assert match_frame(gt, hyp, iou_threshold=0.50) == []
    hyp_ok = [np.array([1.0, 1.0, 11.0, 11.0])]
    assert match_frame(gt, hyp_ok, iou_threshold=0.50) == [(0, 0)]


def test_clear_match_keeps_previous_correspondence() -> None:
    gt = [
        np.array([0.0, 0.0, 10.0, 10.0]),
        np.array([8.0, 0.0, 18.0, 10.0]),
    ]
    hyp = [
        np.array([8.0, 0.0, 18.0, 10.0]),
        np.array([0.0, 0.0, 10.0, 10.0]),
    ]
    pairs = match_frame(
        gt,
        hyp,
        iou_threshold=0.50,
        gt_ids=[1, 2],
        hyp_ids=[20, 10],
        prev_match={1: 10, 2: 20},
    )
    assert set(pairs) == {(0, 1), (1, 0)}


def test_perfect_tracks_score_idf1_one_and_zero_id_switches() -> None:
    gt = {
        1: [{"id": 1, "xyxy": [0.0, 0.0, 10.0, 10.0]}],
        2: [{"id": 1, "xyxy": [1.0, 0.0, 11.0, 10.0]}],
    }
    hyp = {
        1: [{"id": 7, "xyxy": [0.0, 0.0, 10.0, 10.0]}],
        2: [{"id": 7, "xyxy": [1.0, 0.0, 11.0, 10.0]}],
    }
    metrics = score_mot_sequence(gt, hyp, n_frames=2)
    assert metrics["id_switches"] == 0
    assert metrics["idf1"] == pytest.approx(1.0)
    assert metrics["mota"] == pytest.approx(1.0)


def test_id_switch_is_counted_and_lowers_idf1() -> None:
    gt = {
        1: [{"id": 1, "xyxy": [0.0, 0.0, 10.0, 10.0]}],
        2: [{"id": 1, "xyxy": [1.0, 0.0, 11.0, 10.0]}],
    }
    hyp = {
        1: [{"id": 7, "xyxy": [0.0, 0.0, 10.0, 10.0]}],
        2: [{"id": 8, "xyxy": [1.0, 0.0, 11.0, 10.0]}],
    }
    metrics = score_mot_sequence(gt, hyp, n_frames=2)
    assert metrics["id_switches"] == 1
    assert metrics["idf1"] < 1.0


def test_load_mot_gt_keeps_considered_pedestrians_only(tmp_path: Path) -> None:
    gt_path = tmp_path / "gt.txt"
    gt_path.write_text(
        "\n".join(
            [
                "1,1,10,20,30,40,1,1,1",
                "1,2,50,20,30,40,0,1,1",
                "1,3,90,20,30,40,1,7,1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    frames = load_mot_gt(gt_path)
    assert list(frames) == [1]
    assert [obj["id"] for obj in frames[1]] == [1]


def test_load_mot_detections_reads_seven_field_rows(tmp_path: Path) -> None:
    det_path = tmp_path / "det.txt"
    det_path.write_text("1,-1,10,20,30,40,0.9\n1,-1,50,20,30,40,0.01\n", encoding="utf-8")
    frames = load_mot_detections(det_path, conf_threshold=0.0)
    assert len(frames[1]) == 2
    kept = load_mot_detections(det_path, conf_threshold=0.5)
    assert len(kept[1]) == 1


def test_parse_seqinfo(tmp_path: Path) -> None:
    path = tmp_path / "seqinfo.ini"
    path.write_text("[Sequence]\nname=MOT17-09-FRCNN\nseqLength=525\n", encoding="utf-8")
    info = parse_seqinfo(path)
    assert info["name"] == "MOT17-09-FRCNN"
    assert info["seqLength"] == "525"


def test_committed_mot_receipt_schema() -> None:
    receipt_path = Path("results/mot17_09_frcnn_tracker.json")
    if not receipt_path.is_file():
        return
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["schema"] == "lyftium.public_mot_eval.v1"
    assert data["sequence"] == "MOT17-09-FRCNN"
    assert data["n_frames"] == 525
    assert data["metrics"]["n_gt_boxes"] == 5325
    assert "idf1" in data["metrics"]
    assert "id_switches" in data["metrics"]
