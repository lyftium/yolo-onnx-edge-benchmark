from __future__ import annotations

import json
from pathlib import Path

from yolo_edge_bench.mlflow_logger import build_mlflow_payload


def test_mlflow_payload_covers_registry_kd_and_trackers() -> None:
    payload = build_mlflow_payload(
        Path("results/model_registry.json"),
        distill_path=Path("results/distillation_benchmark.json"),
        cpp_tracker_path=Path("results/cpp_tracker_benchmark.json"),
        rust_tracker_path=Path("results/rust_tracker_benchmark.json"),
    )
    assert payload["schema"] == "lyftium.mlflow_runs_export.v1"
    assert payload["run_count"] == len(payload["runs"])
    assert payload["run_count"] >= 17

    names = {r["run_name"] for r in payload["runs"]}
    assert "kd:student_distilled" in names
    assert "tracker:cpp17" in names
    assert "tracker:rust" in names

    stages = {r["tags"]["lifecycle_stage"] for r in payload["runs"]}
    assert {"candidate_verified", "sandbox_rejected", "reference_baseline", "ablation_receipt"} <= stages

    committed = Path("results/mlflow_runs_export.json")
    if committed.is_file():
        assert json.loads(committed.read_text(encoding="utf-8")) == payload
