import json
from pathlib import Path

import pytest

from yolo_edge_bench.labelled import counts
from yolo_edge_bench.paired_report import summarize

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_one_match_per_label_class_and_inclusive_boundary():
    det = {"conf": 0.9, "xyxy": [0, 0, 2, 1], "class_id": 2}
    assert counts([det, det], [2], [[0, 0, 1, 1]]) == [1, 1, 0]
    assert counts([det], [1], [[0, 0, 1, 1]]) == [0, 1, 1]
    assert counts([], [], []) == [0, 0, 0]
    with pytest.raises(ValueError):
        counts([det], [1], [])


def test_greedy_assignment_uses_confidence_before_input_order():
    high = {"conf": 0.9, "xyxy": [0, 0, 2, 1], "class_id": 2}
    low = {"conf": 0.6, "xyxy": [0, 0, 1, 1], "class_id": 2}
    assert counts([low, high], [2, 2], [[0, 0, 2, 1], [0, 0, 4, 1]]) == [1, 1, 1]


def test_report_replays_and_rejects_calibration_overlap_or_lost_objects():
    data = json.loads((RESULTS / "paired.json").read_text())
    assert summarize(data) == json.loads((RESULTS / "paired_summary.json").read_text())
    data["records"][1]["mixed_int8"]["counts"][2] += 1
    with pytest.raises(ValueError, match="Invalid count"):
        summarize(data)
    data["records"][1]["image_id"] = data["calibration_ids"][0]
    with pytest.raises(ValueError, match="overlapping"):
        summarize(data)
