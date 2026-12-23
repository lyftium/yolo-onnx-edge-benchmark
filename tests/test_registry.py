"""Unit tests for the edge model lifecycle registry and automated promotion gates."""

from __future__ import annotations

import json
from pathlib import Path

from yolo_edge_bench.registry import config_fingerprint, evaluate_promotion_registry


def test_registry_blocks_silent_int8_collapse_and_promotes_fp32_head_qdq() -> None:
    bench_path = Path(__file__).resolve().parents[1] / "results" / "edge_benchmark.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    reg = evaluate_promotion_registry(bench)

    assert reg["schema"] == "lyftium.edge_model_registry.v1"
    assert len(reg["config_sha256"]) == 16
    assert reg["config_sha256"] == config_fingerprint(bench)

    by_id = {e["id"]: e for e in reg["entries"]}
    # Naive full-graph static QDQ MUST be rejected in sandbox due to recall collapse
    full_640 = by_id["yolo11n.pt@640:onnxruntime_cpu_int8_static_qdq"]
    assert full_640["stage"] == "sandbox_rejected"
    assert any("recall_vs_ref" in g for g in full_640["failed_gates"])

    # Mixed-precision FP32-head QDQ and CoreML MUST pass all promotion gates
    mixed_640 = by_id["yolo11n.pt@640:onnxruntime_cpu_int8_qdq_fp32_head"]
    assert mixed_640["stage"] == "candidate_verified"
    assert mixed_640["failed_gates"] == []

    mixed_320 = by_id["yolo11n.pt@320:onnxruntime_cpu_int8_qdq_fp32_head"]
    assert mixed_320["stage"] == "candidate_verified"

    coreml_320 = by_id["yolo11n.pt@320:onnxruntime_coreml_fp32"]
    assert coreml_320["stage"] == "candidate_verified"


def test_strict_box_policy_replays_saved_results_and_flags_extra_detections() -> None:
    folder = Path(__file__).resolve().parents[1] / "results"
    data = json.loads((folder / "edge_benchmark.json").read_text())
    strict = evaluate_promotion_registry(data, strict_boxes=True)
    assert strict == json.loads((folder / "model_registry_strict.json").read_text())
    entries = {e["id"]: e for e in strict["entries"]}
    for size, extras in [(640, 2), (320, 1)]:
        mixed = entries[f"yolo11n.pt@{size}:onnxruntime_cpu_int8_qdq_fp32_head"]
        assert mixed["stage"] == "sandbox_rejected"
        assert f"extra_boxes={extras}" in mixed["failed_gates"]
        assert entries[f"yolo11n.pt@{size}:onnxruntime_coreml_fp32"]["stage"] == "candidate_verified"


def test_strict_boxes_rejects_incomplete_and_inconsistent_counts() -> None:
    path = Path(__file__).resolve().parents[1] / "results/edge_benchmark.json"
    data = json.loads(path.read_text())
    target = next(b for b in data["resolutions"][0]["backends"] if b["backend"] == "onnxruntime_coreml_fp32")
    original = target["detection_parity"]
    for changes in ({"ref_count": 4, "matched_count": 4, "cand_count": 4}, {"ref_count": None}, {"ref_count": 0}, {"matched_count": 6},
                    {"cand_count": True}, {"matched_count": 4, "cand_count": 4}):
        target["detection_parity"] = {**original, **changes}
        reg = evaluate_promotion_registry(data, strict_boxes=True)
        entry = next(e for e in reg["entries"] if e["backend"] == target["backend"])
        assert entry["stage"] == "sandbox_rejected"
