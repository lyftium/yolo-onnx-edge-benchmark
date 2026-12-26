"""Unit tests for the ML CI regression gate (`yolo-edge-regress`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from yolo_edge_bench.regression_gate import (
    SCHEMA_REPORT,
    compute_eval_config_sha256,
    evaluate_regression,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_baseline() -> dict:
    return json.loads((REPO_ROOT / "results" / "regression_baseline.json").read_text(encoding="utf-8"))


def test_identical_candidate_passes() -> None:
    baseline = _load_baseline()
    candidate = copy.deepcopy(baseline)
    report = evaluate_regression(baseline, candidate)
    assert report["schema"] == SCHEMA_REPORT
    assert report["f1_checked"] is True
    assert report["eval_config_sha256"]["match"] is True
    assert report["decision"] == "pass"
    assert all(c["decision"] == "pass" for c in report["checks"])


def test_f1_drop_above_threshold_fails() -> None:
    baseline = _load_baseline()
    candidate = copy.deepcopy(baseline)
    for row in candidate["rows"]:
        if row["precision_mode"] == "ptq_mixed_int8":
            row["f1"] = round(row["f1"] - 0.02, 5)
    report = evaluate_regression(baseline, candidate, max_f1_drop=0.01)
    assert report["decision"] == "fail"
    failed = [c for c in report["checks"] if c["decision"] == "fail"]
    assert len(failed) == 1
    assert failed[0]["precision_mode"] == "ptq_mixed_int8"
    assert failed[0]["metric"] == "f1"


def test_p95_regression_on_same_hardware_fails() -> None:
    baseline = _load_baseline()
    candidate = copy.deepcopy(baseline)
    for row in candidate["rows"]:
        if row["precision_mode"] == "ptq_mixed_int8":
            row["p95_ms"] = round(row["p95_ms"] * 1.15, 3)
    report = evaluate_regression(baseline, candidate, max_p95_regression_pct=10.0)
    assert report["decision"] == "fail"
    failed = [c for c in report["checks"] if c["decision"] == "fail"]
    assert len(failed) == 1
    assert failed[0]["precision_mode"] == "ptq_mixed_int8"
    assert failed[0]["metric"] == "p95_ms"


def test_hardware_mismatch_skips_latency() -> None:
    baseline = _load_baseline()
    candidate = copy.deepcopy(baseline)
    for row in candidate["rows"]:
        row["hardware_label"] = "GitHub Actions ubuntu-latest CPU"
        row["p95_ms"] = round(row["p95_ms"] * 2.0, 3)
    report = evaluate_regression(baseline, candidate)
    assert report["decision"] == "pass"
    p95_checks = [c for c in report["checks"] if c["metric"] == "p95_ms"]
    assert p95_checks
    assert all(c["decision"] == "skipped_hardware_mismatch" for c in p95_checks)


def test_config_hash_mismatch_fails_unless_allowed() -> None:
    baseline = _load_baseline()
    candidate = copy.deepcopy(baseline)
    candidate["protocol"]["conf"] = 0.30
    candidate["eval_config_sha256"] = compute_eval_config_sha256(candidate)

    report_fail = evaluate_regression(baseline, candidate)
    assert report_fail["eval_config_sha256"]["match"] is False
    assert report_fail["decision"] == "fail"

    report_ok = evaluate_regression(baseline, candidate, allow_config_change=True)
    assert report_ok["eval_config_sha256"]["match"] is False
    assert report_ok["decision"] == "pass"


def test_missing_baseline_mode_fails() -> None:
    baseline = _load_baseline()
    candidate = copy.deepcopy(baseline)
    candidate["rows"] = [r for r in candidate["rows"] if r["precision_mode"] != "ptq_full_int8"]
    candidate["eval_config_sha256"] = baseline["eval_config_sha256"]
    report = evaluate_regression(baseline, candidate)
    assert report["decision"] == "fail"
    missing = [c for c in report["checks"] if c["metric"] == "presence"]
    assert len(missing) == 1
    assert missing[0]["precision_mode"] == "ptq_full_int8"
    assert missing[0]["decision"] == "fail"


def test_edge_benchmark_baseline_sets_f1_checked_false() -> None:
    edge = json.loads((REPO_ROOT / "results" / "edge_benchmark.json").read_text(encoding="utf-8"))
    report = evaluate_regression(edge, copy.deepcopy(edge))
    assert report["f1_checked"] is False
    assert report["decision"] == "pass"
    assert all(c["metric"] == "p95_ms" for c in report["checks"])


def test_cli_exit_codes_and_registry_untouched(tmp_path: Path) -> None:
    baseline_path = REPO_ROOT / "results" / "regression_baseline.json"
    registry_path = REPO_ROOT / "results" / "model_registry.json"
    registry_before = registry_path.read_bytes()

    out_ok = tmp_path / "report_ok.json"
    rc_ok = main(["--baseline", str(baseline_path), "--candidate", str(baseline_path), "--out", str(out_ok)])
    assert rc_ok == 0
    assert json.loads(out_ok.read_text(encoding="utf-8"))["decision"] == "pass"

    bad = json.loads(baseline_path.read_text(encoding="utf-8"))
    bad["rows"][0]["f1"] = round(bad["rows"][0]["f1"] - 0.05, 5)
    bad_path = tmp_path / "bad_candidate.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")

    out_fail = tmp_path / "report_fail.json"
    rc_fail = main(["--baseline", str(baseline_path), "--candidate", str(bad_path), "--out", str(out_fail)])
    assert rc_fail == 1
    assert json.loads(out_fail.read_text(encoding="utf-8"))["decision"] == "fail"
    assert registry_path.read_bytes() == registry_before


def test_unmeasured_extra_candidate_row_does_not_break_config_hash() -> None:
    baseline = _load_baseline()
    candidate = copy.deepcopy(baseline)
    candidate["rows"].append(
        {
            "precision_mode": "qat_mixed_int8",
            "matched_objects": None,
            "f1": None,
            "f1_ci95_low": None,
            "f1_ci95_high": None,
            "p50_ms": None,
            "p95_ms": None,
            "model_bytes": None,
            "hardware_label": None,
            "source_records": None,
        }
    )
    candidate.pop("eval_config_sha256", None)
    report = evaluate_regression(baseline, candidate)
    assert report["eval_config_sha256"]["match"] is True
    assert report["decision"] == "pass"
