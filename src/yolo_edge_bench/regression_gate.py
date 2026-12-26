"""CI regression gate comparing a candidate precision-mode summary against a frozen baseline.

Reads paired labelled evaluation summaries (`lyftium.edge_precision_modes.v1`) for F1 + latency
gating, or `lyftium.yolo_edge_benchmark.v1` in latency-only mode (`f1_checked: false`).
Never mutates `results/model_registry.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .labelled import CALIBRATION, EVALUATION, MODES, SHARD, SIZE, WEIGHTS
from .paired_report import metrics

SCHEMA_PRECISION_MODES = "lyftium.edge_precision_modes.v1"
SCHEMA_EDGE_BENCHMARK = "lyftium.yolo_edge_benchmark.v1"
SCHEMA_REPORT = "lyftium.edge_regression_gate.v1"

PAIRED_MODE_MAP: dict[str, str] = {
    "fp32": "fp32",
    "full_int8": "ptq_full_int8",
    "mixed_int8": "ptq_mixed_int8",
}

DEFAULT_HARDWARE_LABEL = "Apple M1 Pro CPU, 2 intra-op threads"


def compute_eval_config_sha256(summary: dict[str, Any]) -> str:
    """Full 64-hex SHA-256 over the canonical evaluation protocol and pinned input hashes."""
    dataset = summary.get("dataset", {})
    protocol = summary.get("protocol", {})
    rows = summary.get("rows", [])
    modes = sorted(str(r["precision_mode"]) for r in rows if "precision_mode" in r and r.get("f1") is not None)
    payload = {
        "shard_sha256": dataset.get("shard_sha256"),
        "weights_sha256": summary.get("weights_sha256"),
        "imgsz": protocol.get("imgsz"),
        "conf": protocol.get("conf"),
        "nms_iou": protocol.get("nms_iou"),
        "match_iou": protocol.get("match_iou"),
        "calibration_images": dataset.get("calibration_images"),
        "evaluation_images": dataset.get("evaluation_images"),
        "modes": modes,
        "bootstrap_seed": protocol.get("bootstrap_seed"),
        "bootstrap_resamples": protocol.get("bootstrap_resamples"),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_precision_summary_from_paired(
    paired_data: dict[str, Any],
    *,
    hardware_label: str = DEFAULT_HARDWARE_LABEL,
    source_records: str = "results/paired.json",
) -> dict[str, Any]:
    """Deterministically build a `lyftium.edge_precision_modes.v1` summary from `results/paired.json`."""
    rows_raw = paired_data["records"]
    ids = paired_data["calibration_ids"] + [row["image_id"] for row in rows_raw]
    if (
        len(set(ids)) != len(ids)
        or len(paired_data["calibration_ids"]) != CALIBRATION
        or len(rows_raw) != EVALUATION
        or paired_data["shard_sha256"] != SHARD
        or paired_data["weights_sha256"] != WEIGHTS
    ):
        raise ValueError("Unexpected inputs, incomplete split or overlapping images")

    counts = np.array([[row[k]["counts"] for k in MODES] for row in rows_raw])
    latency = np.array([[row[k]["ms"] for k in MODES] for row in rows_raw])
    total = counts.sum(axis=0)
    observed = metrics(total)

    rng = np.random.default_rng(42)
    boot = np.concatenate(
        [
            metrics(counts[rng.integers(len(rows_raw), size=(100, len(rows_raw)))].sum(axis=1))
            for _ in range(50)
        ]
    )

    out_rows: list[dict[str, Any]] = []
    for j, key in enumerate(MODES):
        f1_ci = np.percentile(boot[:, j, 2], [2.5, 97.5]).round(5).tolist()
        p50, p95 = np.percentile(latency[:, j], [50, 95]).round(3).tolist()
        out_rows.append(
            {
                "precision_mode": PAIRED_MODE_MAP[key],
                "p50_ms": p50,
                "p95_ms": p95,
                "matched_objects": int(total[j, 0]),
                "f1": round(float(observed[j, 2]), 5),
                "f1_ci95_low": float(f1_ci[0]),
                "f1_ci95_high": float(f1_ci[1]),
                "model_bytes": None,
                "hardware_label": hardware_label,
                "source_records": source_records,
            }
        )

    paired_comparisons: list[dict[str, Any]] = []
    for j, key in enumerate(MODES):
        if j == 0:
            continue
        delta = boot[:, j, 2] - boot[:, 0, 2]
        ci = np.percentile(delta, [2.5, 97.5]).round(5).tolist()
        p50_ratio = round(float(out_rows[j]["p50_ms"] / out_rows[0]["p50_ms"]), 4)
        paired_comparisons.append(
            {
                "a": PAIRED_MODE_MAP[key],
                "b": PAIRED_MODE_MAP[MODES[0]],
                "f1_delta": round(float(observed[j, 2] - observed[0, 2]), 5),
                "delta_ci95": ci,
                "p50_ratio": p50_ratio,
            }
        )

    summary: dict[str, Any] = {
        "schema": SCHEMA_PRECISION_MODES,
        "dataset": {
            "name": "detection-datasets/coco validation shard",
            "shard_sha256": SHARD,
            "calibration_images": CALIBRATION,
            "evaluation_images": EVALUATION,
            "objects": int(sum(row["objects"] for row in rows_raw)),
        },
        "weights_sha256": WEIGHTS,
        "protocol": {
            "imgsz": SIZE,
            "conf": 0.25,
            "nms_iou": 0.45,
            "match_iou": 0.5,
            "bootstrap_resamples": 5000,
            "bootstrap_seed": 42,
        },
        "rows": out_rows,
        "paired_comparisons": paired_comparisons,
        "separate_blocks": [
            {
                "name": "kd_classification_eoir",
                "source": "results/distillation_benchmark.json",
                "note": "classification on synthetic 32x32 EO/IR chips; not comparable with COCO detection rows",
            },
            {
                "name": "tensorrt_t4",
                "source": "results/tensorrt.json",
                "note": "Tesla T4, 64 images, FP32 vs FP16; different timer and subset",
            },
        ],
        "limits": [
            "single operating point, not COCO AP",
            "one calibration set",
            "latency depends on host load",
        ],
    }
    summary["eval_config_sha256"] = compute_eval_config_sha256(summary)
    return summary


def _edge_benchmark_config_hash(data: dict[str, Any]) -> str:
    payload = {
        "model": data.get("model"),
        "config": data.get("config"),
        "resolutions": [
            {"imgsz": r.get("imgsz"), "input_source": r.get("input_source")}
            for r in data.get("resolutions", [])
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _evaluate_edge_benchmark_latency_only(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_f1_drop: float,
    max_p95_regression_pct: float,
    allow_config_change: bool,
    baseline_path: str,
    candidate_path: str,
) -> dict[str, Any]:
    base_hash = _edge_benchmark_config_hash(baseline)
    cand_hash = _edge_benchmark_config_hash(candidate)
    hash_match = base_hash == cand_hash

    same_hw = bool(baseline.get("hardware")) and baseline.get("hardware") == candidate.get("hardware")

    cand_index: dict[str, dict[str, Any]] = {}
    for res in candidate.get("resolutions", []):
        imgsz = res.get("imgsz")
        for b in res.get("backends", []):
            cand_index[f"{b['backend']}@{imgsz}"] = b

    checks: list[dict[str, Any]] = []
    any_fail = (not hash_match) and (not allow_config_change)

    for res in baseline.get("resolutions", []):
        imgsz = res.get("imgsz")
        for b in res.get("backends", []):
            mode_key = f"{b['backend']}@{imgsz}"
            base_p95 = float(b["p95_ms"])
            limit = round(base_p95 * (1.0 + max_p95_regression_pct / 100.0), 3)
            c = cand_index.get(mode_key)
            if c is None:
                checks.append(
                    {
                        "precision_mode": mode_key,
                        "metric": "presence",
                        "baseline": "present",
                        "candidate": "missing",
                        "limit": "present",
                        "decision": "fail",
                    }
                )
                any_fail = True
                continue
            cand_p95 = float(c["p95_ms"])
            if not same_hw:
                decision = "skipped_hardware_mismatch"
            elif cand_p95 > base_p95 * (1.0 + max_p95_regression_pct / 100.0):
                decision = "fail"
                any_fail = True
            else:
                decision = "pass"
            checks.append(
                {
                    "precision_mode": mode_key,
                    "metric": "p95_ms",
                    "baseline": base_p95,
                    "candidate": cand_p95,
                    "limit": limit,
                    "decision": decision,
                }
            )

    return {
        "schema": SCHEMA_REPORT,
        "baseline": baseline_path,
        "candidate": candidate_path,
        "thresholds": {
            "max_f1_drop": max_f1_drop,
            "max_p95_regression_pct": max_p95_regression_pct,
        },
        "eval_config_sha256": {
            "baseline": base_hash,
            "candidate": cand_hash,
            "match": hash_match,
        },
        "f1_checked": False,
        "checks": checks,
        "decision": "fail" if any_fail else "pass",
    }


def evaluate_regression(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_f1_drop: float = 0.01,
    max_p95_regression_pct: float = 10.0,
    allow_config_change: bool = False,
    baseline_path: str = "results/regression_baseline.json",
    candidate_path: str = "results/precision_modes.json",
) -> dict[str, Any]:
    """Compare candidate against frozen baseline and return a `lyftium.edge_regression_gate.v1` report."""
    base_schema = baseline.get("schema")
    if base_schema == SCHEMA_EDGE_BENCHMARK:
        if candidate.get("schema") != SCHEMA_EDGE_BENCHMARK:
            raise ValueError(f"Expected candidate schema {SCHEMA_EDGE_BENCHMARK!r}")
        return _evaluate_edge_benchmark_latency_only(
            baseline,
            candidate,
            max_f1_drop=max_f1_drop,
            max_p95_regression_pct=max_p95_regression_pct,
            allow_config_change=allow_config_change,
            baseline_path=baseline_path,
            candidate_path=candidate_path,
        )

    if base_schema != SCHEMA_PRECISION_MODES:
        raise ValueError(f"Unsupported baseline schema: {base_schema!r}")
    if candidate.get("schema") != SCHEMA_PRECISION_MODES:
        raise ValueError(f"Unsupported candidate schema: {candidate.get('schema')!r}")

    base_hash = baseline.get("eval_config_sha256") or compute_eval_config_sha256(baseline)
    cand_hash = candidate.get("eval_config_sha256") or compute_eval_config_sha256(candidate)
    hash_match = base_hash == cand_hash

    cand_rows = {str(r["precision_mode"]): r for r in candidate.get("rows", [])}
    checks: list[dict[str, Any]] = []
    any_fail = (not hash_match) and (not allow_config_change)

    for b in baseline.get("rows", []):
        mode = str(b["precision_mode"])
        if b.get("f1") is None:
            checks.append(
                {
                    "precision_mode": mode,
                    "metric": "f1",
                    "baseline": None,
                    "candidate": None,
                    "limit": None,
                    "decision": "skipped_unmeasured",
                }
            )
            continue
        c = cand_rows.get(mode)
        if c is None:
            checks.append(
                {
                    "precision_mode": mode,
                    "metric": "presence",
                    "baseline": "present",
                    "candidate": "missing",
                    "limit": "present",
                    "decision": "fail",
                }
            )
            any_fail = True
            continue

        if c.get("f1") is None:
            checks.append(
                {
                    "precision_mode": mode,
                    "metric": "f1",
                    "baseline": float(b["f1"]),
                    "candidate": None,
                    "limit": round(float(b["f1"]) - max_f1_drop, 5),
                    "decision": "fail",
                }
            )
            any_fail = True
            continue
        base_f1 = float(b["f1"])
        cand_f1 = float(c["f1"])
        f1_limit = round(base_f1 - max_f1_drop, 5)
        f1_decision = "fail" if (base_f1 - cand_f1) > max_f1_drop else "pass"
        if f1_decision == "fail":
            any_fail = True
        checks.append(
            {
                "precision_mode": mode,
                "metric": "f1",
                "baseline": base_f1,
                "candidate": cand_f1,
                "limit": f1_limit,
                "decision": f1_decision,
            }
        )

        base_p95 = float(b["p95_ms"])
        cand_p95 = float(c["p95_ms"])
        p95_limit = round(base_p95 * (1.0 + max_p95_regression_pct / 100.0), 3)
        base_hw = b.get("hardware_label")
        cand_hw = c.get("hardware_label")
        if not base_hw or base_hw != cand_hw:
            p95_decision = "skipped_hardware_mismatch"
        elif cand_p95 > base_p95 * (1.0 + max_p95_regression_pct / 100.0):
            p95_decision = "fail"
            any_fail = True
        else:
            p95_decision = "pass"
        checks.append(
            {
                "precision_mode": mode,
                "metric": "p95_ms",
                "baseline": base_p95,
                "candidate": cand_p95,
                "limit": p95_limit,
                "decision": p95_decision,
            }
        )

    return {
        "schema": SCHEMA_REPORT,
        "baseline": baseline_path,
        "candidate": candidate_path,
        "thresholds": {
            "max_f1_drop": max_f1_drop,
            "max_p95_regression_pct": max_p95_regression_pct,
        },
        "eval_config_sha256": {
            "baseline": base_hash,
            "candidate": cand_hash,
            "match": hash_match,
        },
        "f1_checked": True,
        "checks": checks,
        "decision": "fail" if any_fail else "pass",
    }


def format_report_table(report: dict[str, Any]) -> str:
    lines = [
        f"schema={report['schema']} f1_checked={report['f1_checked']} "
        f"config_match={report['eval_config_sha256']['match']} decision={report['decision']}",
        f"{'mode':<34} {'metric':<10} {'baseline':>10} {'candidate':>10} {'threshold':>10} {'decision':<26}",
        "-" * 105,
    ]
    for chk in report["checks"]:
        lines.append(
            f"{str(chk['precision_mode']):<34} {str(chk['metric']):<10} "
            f"{str(chk['baseline']):>10} {str(chk['candidate']):>10} "
            f"{str(chk['limit']):>10} {str(chk['decision']):<26}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yolo-edge-regress",
        description="Gate candidate precision-mode F1 and p95 latency against a frozen baseline.",
    )
    parser.add_argument("--baseline", type=Path, help="Frozen baseline JSON path.")
    parser.add_argument("--candidate", type=Path, help="Candidate summary JSON path.")
    parser.add_argument(
        "--build-from-paired",
        type=Path,
        help="Optional: build a lyftium.edge_precision_modes.v1 summary from paired.json and write to --out.",
    )
    parser.add_argument(
        "--hardware-label",
        default=DEFAULT_HARDWARE_LABEL,
        help="Hardware label used with --build-from-paired.",
    )
    parser.add_argument("--max-f1-drop", type=float, default=0.01)
    parser.add_argument("--max-p95-regression-pct", type=float, default=10.0)
    parser.add_argument("--allow-config-change", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/regression_gate_report.json"),
        help="Output JSON report path.",
    )
    args = parser.parse_args(argv)

    if args.build_from_paired is not None:
        paired = json.loads(args.build_from_paired.read_text(encoding="utf-8"))
        summary = build_precision_summary_from_paired(
            paired,
            hardware_label=args.hardware_label,
            source_records=str(args.build_from_paired),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.baseline is None or args.candidate is None:
        parser.error("--baseline and --candidate are required unless --build-from-paired is set")

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    report = evaluate_regression(
        baseline,
        candidate,
        max_f1_drop=args.max_f1_drop,
        max_p95_regression_pct=args.max_p95_regression_pct,
        allow_config_change=args.allow_config_change,
        baseline_path=str(args.baseline),
        candidate_path=str(args.candidate),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_report_table(report))
    return 0 if report["decision"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
