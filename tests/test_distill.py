from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from yolo_edge_bench.distill import CLASS_NAMES, compute_macro_f1, generate_eoir_target_dataset


def test_eoir_dataset_is_deterministic_and_balanced() -> None:
    ds1 = generate_eoir_target_dataset(n_train=60, n_test=30, seed=7)
    ds2 = generate_eoir_target_dataset(n_train=60, n_test=30, seed=7)
    assert np.array_equal(ds1["x_train"], ds2["x_train"])
    assert np.array_equal(ds1["y_test"], ds2["y_test"])
    assert ds1["x_train"].shape == (60, 1, 32, 32)
    assert ds1["x_test"].shape == (30, 1, 32, 32)
    counts = np.bincount(ds1["y_train"], minlength=len(CLASS_NAMES))
    assert np.all(counts == 10)


def test_macro_f1_exact_and_imperfect() -> None:
    y = np.array([0, 1, 2, 0, 1, 2])
    assert compute_macro_f1(y, y, 3) == 1.0
    pred = np.array([0, 1, 2, 0, 2, 2])
    f1 = compute_macro_f1(y, pred, 3)
    assert 0.7 < f1 < 0.9


def test_committed_distillation_receipt_schema() -> None:
    receipt_path = Path("results/distillation_benchmark.json")
    if not receipt_path.is_file():
        return
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["schema"] == "lyftium.edge_distillation_benchmark.v1"
    for key in ("teacher_resnet", "student_scratch", "student_distilled"):
        assert key in data["models"]
        assert 0.0 <= data["models"][key]["accuracy"] <= 1.0
    assert data["summary"]["param_compression_ratio"] > 10.0
    assert data["summary"]["ort_speedup_vs_teacher"] > 2.0
