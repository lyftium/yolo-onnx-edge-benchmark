"""Lightweight pure-CPU unit tests for yolo_edge_bench.precision_report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yolo_edge_bench.precision_modes import convert_paired_records, merge_mode_records
from yolo_edge_bench.precision_report import (
    SCHEMA_PRECISION_MODES,
    build_precision_modes_report,
    load_and_build_report,
    main,
    render_markdown_table,
)

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
DOCS = REPO / "docs"


def test_committed_precision_modes_matches_live_rebuild_and_paired_summary():
    # Legacy Apple M1 Pro rows still rebuild exactly from the untouched paired records.
    legacy = load_and_build_report(paired_path=RESULTS / "paired.json")
    # Committed summary is rebuilt from the Linux x86_64 re-measurement records.
    live = load_and_build_report(
        paired_path=RESULTS / "paired.json",
        extra_records_path=RESULTS / "precision_modes_records.json",
    )
    disk = json.loads((RESULTS / "precision_modes.json").read_text(encoding="utf-8"))
    assert live == disk
    assert live["schema"] == SCHEMA_PRECISION_MODES
    assert live["dataset"]["calibration_images"] == 32
    assert live["dataset"]["evaluation_images"] == 512
    assert live["dataset"]["objects"] == 3767
    for row in live["rows"]:
        if row["status"] == "measured":
            assert row["hardware_label"] == "Linux x86_64 Intel Xeon CPU, 2 intra-op threads"
            assert row["source_records"] == "results/precision_modes_records.json"
            assert row["model_bytes"] > 0
    records = json.loads((RESULTS / "precision_modes_records.json").read_text(encoding="utf-8"))
    assert records["protocol"]["intra_op_threads"] == 2
    assert records["protocol"]["inter_op_threads"] == 1
    assert len(records["records"]) == 512
    assert "qat_mixed_int8" not in records["modes"]

    # Verify exact parity of the legacy rebuild with untouched results/paired_summary.json
    paired_summary = json.loads((RESULTS / "paired_summary.json").read_text(encoding="utf-8"))
    by_mode = {r["precision_mode"]: r for r in legacy["rows"]}
    live_by_mode = {r["precision_mode"]: r for r in live["rows"]}
    comp_map = {(c["a"], c["b"]): c for c in legacy["paired_comparisons"]}

    for legacy, canon in [("fp32", "fp32"), ("mixed_int8", "ptq_mixed_int8"), ("full_int8", "ptq_full_int8")]:
        row = by_mode[canon]
        ref = paired_summary[legacy]
        assert row["matched_objects"] == ref["tp_fp_fn"][0]
        assert row["f1"] == ref["f1"]
        assert row["f1_ci95_low"] <= row["f1"] <= row["f1_ci95_high"]
        assert [row["p50_ms"], row["p95_ms"]] == ref["latency_ms_p50_p95"]
        assert row["model_bytes"] is None
        if canon != "fp32":
            assert comp_map[(canon, "fp32")]["f1_delta"] == ref["f1_delta_vs_fp32"]
            assert comp_map[(canon, "fp32")]["delta_ci95"] == ref["delta_ci95"]
        measured = live_by_mode[canon]
        assert measured["f1_ci95_low"] <= measured["f1"] <= measured["f1_ci95_high"]

    # Pending QAT row must be explicitly null (never fabricated)
    qat_row = live_by_mode["qat_mixed_int8"]
    assert qat_row["status"] == "pending_measurement"
    assert qat_row["f1"] is None
    assert qat_row["p50_ms"] is None
    live_comp = {(c["a"], c["b"]): c for c in live["paired_comparisons"]}
    assert live_comp[("qat_mixed_int8", "ptq_mixed_int8")]["f1_delta"] is None
    assert live_comp[("qat_mixed_int8", "fp32")]["p50_ratio"] is None

    # Separate non-comparable blocks present
    block_names = {b["name"] for b in live["separate_blocks"]}
    assert block_names == {"kd_classification_eoir", "tensorrt_t4"}


def test_cross_hardware_latency_ratio_is_null_and_same_hardware_is_computed():
    # Build tiny synthetic 16-image dataset with two different hardware labels
    cal_ids = [1, 2]
    rows = []
    for i in range(16):
        rows.append(
            {
                "image_id": 100 + i,
                "objects": 6,
                "fp32": {"counts": [5, 1, 1], "ms": 20.0},
                "mixed_int8": {"counts": [4, 1, 2], "ms": 10.0},
            }
        )
    base = convert_paired_records(
        {
            "shard_sha256": "s" * 64,
            "weights_sha256": "w" * 64,
            "calibration_ids": cal_ids,
            "records": rows,
        },
        hardware_label="Host A CPU, 2 intra-op threads",
    )
    qat_add = {
        "shard_sha256": "s" * 64,
        "weights_sha256": "w" * 64,
        "calibration_ids": cal_ids,
        "modes": {
            "qat_mixed_int8": {
                "hardware_label": "Host B CPU, 2 intra-op threads",
                "model_bytes": 2800000,
                "source_records": "results/precision_modes_records.json",
            }
        },
        "records": [
            {"image_id": 100 + i, "objects": 6, "qat_mixed_int8": {"counts": [5, 0, 1], "ms": 12.0}}
            for i in range(16)
        ],
    }
    merged = merge_mode_records(base, qat_add)
    rep = build_precision_modes_report(
        merged,
        include_pending_modes=(),
        bootstrap_resamples=200,
        expected_calibration=2,
        expected_evaluation=16,
        expected_shard="s" * 64,
        expected_weights="w" * 64,
    )
    comps = {(c["a"], c["b"]): c for c in rep["paired_comparisons"]}
    # Same hardware -> ratio computed
    assert comps[("ptq_mixed_int8", "fp32")]["p50_ratio"] == 0.5
    # Different hardware -> ratio strictly None
    assert comps[("qat_mixed_int8", "ptq_mixed_int8")]["p50_ratio"] is None
    assert comps[("qat_mixed_int8", "ptq_mixed_int8")]["f1_delta"] > 0


def test_markdown_rendering_and_cli(capsys: pytest.CaptureFixture[str]):
    rc = main([
        "--paired", str(RESULTS / "paired.json"),
        "--extra-records", str(RESULTS / "precision_modes_records.json"),
        "--markdown",
    ])
    assert rc == 0
    table = capsys.readouterr().out
    assert "| precision_mode | matched | F1 [95% CI] |" in table
    assert "`fp32`" in table
    assert "`ptq_mixed_int8`" in table
    assert "`qat_mixed_int8`" in table
    assert "— (unmeasured)" in table
    assert "Linux x86_64 Intel Xeon CPU, 2 intra-op threads" in table
    doc = (DOCS / "precision-modes.md").read_text(encoding="utf-8")
    for line in table.strip().splitlines():
        assert line in doc


def test_clean_room_invariants_on_precision_modes_artifacts():
    json_text = (RESULTS / "precision_modes.json").read_text(encoding="utf-8")
    doc_text = (DOCS / "precision-modes.md").read_text(encoding="utf-8")
    combined = json_text + "\n" + doc_text
    for forbidden in ("GOLLAMC", "74.0%", "69.2%", "0.802", "0.765", "Jetson Orin"):
        assert forbidden not in combined, f"Forbidden token found: {forbidden}"


def test_map_receipt_matches_precision_modes_and_keeps_qat_pending():
    receipt = json.loads((RESULTS / "precision_modes_map.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS / "precision_modes.json").read_text(encoding="utf-8"))
    assert receipt["shard_sha256"] == summary["dataset"]["shard_sha256"]
    assert receipt["weights_sha256"] == summary["weights_sha256"]
    assert receipt["n_images"] == 512
    assert receipt["n_objects"] == 3767
    assert receipt["threads"] == 2
    assert receipt["seed"] == 42
    rows = {r["precision_mode"]: r for r in summary["rows"]}
    assert set(receipt["modes"]) == {"fp32", "ptq_mixed_int8", "ptq_full_int8"}
    for mode, ap in receipt["modes"].items():
        assert 0.0 <= ap["map50_95"] <= ap["map50"] <= 1.0
        assert ap["model_bytes"] == rows[mode]["model_bytes"]
    assert rows["qat_mixed_int8"]["status"] == "pending_measurement"
    assert "qat_mixed_int8" not in receipt["modes"]
