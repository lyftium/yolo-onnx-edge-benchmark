"""Build results/precision_modes.json and Markdown comparison table on CPU (NumPy only).

Reuses the exact paired image bootstrap resampling protocol (seed=42, 5,000
resamples in 50 batches of 100) from paired_report.py so every mode on the
512-image COCO subset shares the same resampled image indices and existing
paired_summary.json numbers match to 5 decimal places.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .labelled import CALIBRATION, EVALUATION, SHARD, SIZE, WEIGHTS
from .paired_report import metrics
from .precision_modes import (
    DEFAULT_PAIRED_HARDWARE_LABEL,
    convert_paired_records,
    merge_mode_records,
)

SCHEMA_PRECISION_MODES = "lyftium.edge_precision_modes.v1"
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 42

DEFAULT_SEPARATE_BLOCKS: list[dict[str, str]] = [
    {
        "name": "kd_classification_eoir",
        "source": "results/distillation_benchmark.json",
        "note": (
            "classification on synthetic 32x32 EO/IR chips; "
            "not comparable with COCO detection rows"
        ),
    },
    {
        "name": "tensorrt_t4",
        "source": "results/tensorrt.json",
        "note": "Tesla T4, 64 images, FP32 vs FP16; different timer and subset",
    },
]

DEFAULT_LIMITS: list[str] = [
    "single operating point (conf=0.25, NMS IoU=0.45, match IoU=0.50), not COCO AP",
    "one 32-image calibration set",
    "latency depends on host load and is only compared within the same hardware_label",
]

# Preferred display order for detection modes.
DISPLAY_ORDER: tuple[str, ...] = (
    "fp32",
    "ptq_mixed_int8",
    "ptq_full_int8",
    "qat_mixed_int8",
    "ptq_mixed_int8_finetuned",
    "ptq_dynamic_int8",
    "kd_student_fp32",
    "kd_student_mixed_int8",
)


def _validate_records_payload(
    data: dict[str, Any],
    mode_names: Sequence[str],
    *,
    expected_calibration: int = CALIBRATION,
    expected_evaluation: int = EVALUATION,
    expected_shard: str | None = SHARD,
    expected_weights: str | None = WEIGHTS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate split integrity, counts, and latency arrays for all present modes."""
    rows = data["records"]
    cal_ids = data["calibration_ids"]
    ids = list(cal_ids) + [row["image_id"] for row in rows]

    if (
        len(set(ids)) != len(ids)
        or len(cal_ids) != expected_calibration
        or len(rows) != expected_evaluation
        or (expected_shard is not None and data["shard_sha256"] != expected_shard)
        or (expected_weights is not None and data["weights_sha256"] != expected_weights)
    ):
        raise ValueError("Unexpected inputs, incomplete split or overlapping images")

    if not mode_names:
        raise ValueError("At least one measured precision mode is required")

    counts_arr = np.array(
        [[row[m]["counts"] for m in mode_names] for row in rows], dtype=np.int64
    )
    latency_arr = np.array(
        [[row[m]["ms"] for m in mode_names] for row in rows], dtype=np.float64
    )
    obj_counts = np.array([row["objects"] for row in rows], dtype=np.int64)

    if (
        counts_arr.shape != (expected_evaluation, len(mode_names), 3)
        or (counts_arr < 0).any()
        or not np.isfinite(latency_arr).all()
        or (latency_arr <= 0).any()
        or not np.all(counts_arr[:, :, 0] + counts_arr[:, :, 2] == obj_counts[:, None])
    ):
        raise ValueError("Invalid count or latency")

    return counts_arr, latency_arr, int(obj_counts.sum())


def _ordered_modes(present: Sequence[str]) -> list[str]:
    ordered = [m for m in DISPLAY_ORDER if m in present]
    extras = sorted(m for m in present if m not in ordered)
    return ordered + extras


def _paired_comparison_entry(
    mode_a: str,
    mode_b: str,
    *,
    mode_index: dict[str, int],
    observed: np.ndarray,
    boot: np.ndarray,
    row_by_mode: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build one paired comparison entry; unmeasured modes remain explicitly null."""
    if mode_a not in mode_index or mode_b not in mode_index:
        return {
            "a": mode_a,
            "b": mode_b,
            "f1_delta": None,
            "delta_ci95": [None, None],
            "p50_ratio": None,
        }
    ia = mode_index[mode_a]
    ib = mode_index[mode_b]
    delta_obs = float(observed[ia, 2] - observed[ib, 2])
    delta_boot = boot[:, ia, 2] - boot[:, ib, 2]
    ci95 = np.percentile(delta_boot, [2.5, 97.5]).round(5).tolist()

    row_a = row_by_mode[mode_a]
    row_b = row_by_mode[mode_b]
    hw_a = row_a.get("hardware_label")
    hw_b = row_b.get("hardware_label")
    p50_a = row_a.get("p50_ms")
    p50_b = row_b.get("p50_ms")
    # Never compute latency ratios across different hardware labels.
    if (
        hw_a is not None
        and hw_a == hw_b
        and p50_a is not None
        and p50_b is not None
        and p50_b > 0
    ):
        p50_ratio: float | None = round(float(p50_a / p50_b), 4)
    else:
        p50_ratio = None

    return {
        "a": mode_a,
        "b": mode_b,
        "f1_delta": round(delta_obs, 5),
        "delta_ci95": ci95,
        "p50_ratio": p50_ratio,
    }


def build_precision_modes_report(
    records_payload: dict[str, Any],
    *,
    include_pending_modes: Sequence[str] = ("qat_mixed_int8",),
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    expected_calibration: int = CALIBRATION,
    expected_evaluation: int = EVALUATION,
    expected_shard: str | None = SHARD,
    expected_weights: str | None = WEIGHTS,
) -> dict[str, Any]:
    """Compute results/precision_modes.json from normalized multi-mode records."""
    if not records_payload.get("records"):
        raise ValueError("No evaluation records present")
    if bootstrap_resamples <= 0 or bootstrap_resamples % 100 != 0:
        raise ValueError("bootstrap_resamples must be a positive multiple of 100")

    first_row = records_payload["records"][0]
    present = [k for k in first_row.keys() if k not in ("image_id", "objects")]
    mode_names = _ordered_modes(present)

    counts_arr, latency_arr, total_objects = _validate_records_payload(
        records_payload,
        mode_names,
        expected_calibration=expected_calibration,
        expected_evaluation=expected_evaluation,
        expected_shard=expected_shard,
        expected_weights=expected_weights,
    )

    n_rows = len(records_payload["records"])
    total = counts_arr.sum(axis=0)
    observed = metrics(total)

    # Identical RNG sequence to paired_report.py: batches of 100 resamples.
    rng = np.random.default_rng(bootstrap_seed)
    n_batches = bootstrap_resamples // 100
    boot = np.concatenate(
        [
            metrics(counts_arr[rng.integers(n_rows, size=(100, n_rows))].sum(axis=1))
            for _ in range(n_batches)
        ]
    )

    modes_meta = records_payload.get("modes", {})
    mode_index = {m: j for j, m in enumerate(mode_names)}

    rows_out: list[dict[str, Any]] = []
    row_by_mode: dict[str, dict[str, Any]] = {}

    for j, mode in enumerate(mode_names):
        p50, p95 = np.percentile(latency_arr[:, j], [50, 95]).round(3).tolist()
        f1_ci_low, f1_ci_high = np.percentile(boot[:, j, 2], [2.5, 97.5]).round(5).tolist()
        meta = modes_meta.get(mode, {})
        row_obj: dict[str, Any] = {
            "precision_mode": mode,
            "status": "measured",
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "matched_objects": int(total[j, 0]),
            "tp_fp_fn": [int(x) for x in total[j].tolist()],
            "precision": round(float(observed[j, 0]), 5),
            "recall": round(float(observed[j, 1]), 5),
            "f1": round(float(observed[j, 2]), 5),
            "f1_ci95_low": float(f1_ci_low),
            "f1_ci95_high": float(f1_ci_high),
            "model_bytes": meta.get("model_bytes", None),
            "hardware_label": meta.get("hardware_label", DEFAULT_PAIRED_HARDWARE_LABEL),
            "source_records": meta.get("source_records", "results/paired.json"),
        }
        rows_out.append(row_obj)
        row_by_mode[mode] = row_obj

    for pending in include_pending_modes:
        if pending in row_by_mode:
            continue
        pending_row = {
            "precision_mode": pending,
            "status": "pending_measurement",
            "p50_ms": None,
            "p95_ms": None,
            "matched_objects": None,
            "tp_fp_fn": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "f1_ci95_low": None,
            "f1_ci95_high": None,
            "model_bytes": None,
            "hardware_label": None,
            "source_records": None,
        }
        rows_out.append(pending_row)
        row_by_mode[pending] = pending_row

    comparison_pairs: list[tuple[str, str]] = []
    if "fp32" in row_by_mode:
        for m in [r["precision_mode"] for r in rows_out]:
            if m != "fp32":
                comparison_pairs.append((m, "fp32"))
    if "ptq_mixed_int8" in row_by_mode:
        for m in [r["precision_mode"] for r in rows_out]:
            if m not in ("fp32", "ptq_mixed_int8"):
                comparison_pairs.append((m, "ptq_mixed_int8"))

    seen_pairs: set[tuple[str, str]] = set()
    paired_comparisons: list[dict[str, Any]] = []
    for a, b in comparison_pairs:
        if (a, b) in seen_pairs:
            continue
        seen_pairs.add((a, b))
        paired_comparisons.append(
            _paired_comparison_entry(
                a,
                b,
                mode_index=mode_index,
                observed=observed,
                boot=boot,
                row_by_mode=row_by_mode,
            )
        )

    return {
        "schema": SCHEMA_PRECISION_MODES,
        "dataset": {
            "name": "detection-datasets/coco validation shard",
            "shard_sha256": records_payload["shard_sha256"],
            "calibration_images": len(records_payload["calibration_ids"]),
            "evaluation_images": n_rows,
            "objects": total_objects,
        },
        "weights_sha256": records_payload["weights_sha256"],
        "protocol": {
            "imgsz": SIZE,
            "conf": 0.25,
            "nms_iou": 0.45,
            "match_iou": 0.5,
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
        },
        "rows": rows_out,
        "paired_comparisons": paired_comparisons,
        "separate_blocks": list(DEFAULT_SEPARATE_BLOCKS),
        "limits": list(DEFAULT_LIMITS),
    }


def _fmt_f1_ci(f1: float | None, low: float | None, high: float | None) -> str:
    if f1 is None or low is None or high is None:
        return "— (unmeasured)"
    return f"{f1:.5f} [{low:.5f}, {high:.5f}]"


def _fmt_delta_ci(comp: dict[str, Any] | None, *, is_self: bool = False) -> str:
    if is_self:
        return "—"
    if comp is None or comp["f1_delta"] is None:
        return "— (unmeasured)"
    lo, hi = comp["delta_ci95"]
    return f"{comp['f1_delta']:+.5f} [{lo:+.5f}, {hi:+.5f}]"


def render_markdown_table(report: dict[str, Any]) -> str:
    """Render the Spec 2.2 paired comparison Markdown table."""
    comp_map = {(c["a"], c["b"]): c for c in report.get("paired_comparisons", [])}
    lines = [
        "| precision_mode | matched | F1 [95% CI] | ΔF1 vs FP32 [95% CI] "
        "| ΔF1 vs PTQ mixed [95% CI] | p50 / p95 ms | model_bytes | hardware_label |",
        "|---|---:|---|---|---|---|---:|---|",
    ]
    bt = chr(96)
    for row in report["rows"]:
        mode = row["precision_mode"]
        matched = (
            f"{row['matched_objects']:,}"
            if row["matched_objects"] is not None
            else "— (unmeasured)"
        )
        f1_col = _fmt_f1_ci(row["f1"], row["f1_ci95_low"], row["f1_ci95_high"])
        d_fp32 = _fmt_delta_ci(comp_map.get((mode, "fp32")), is_self=(mode == "fp32"))
        d_mix = _fmt_delta_ci(
            comp_map.get((mode, "ptq_mixed_int8")),
            is_self=(mode in ("fp32", "ptq_mixed_int8")),
        )
        if row["p50_ms"] is not None and row["p95_ms"] is not None:
            lat = f"{row['p50_ms']:.3f} / {row['p95_ms']:.3f}"
        else:
            lat = "— (unmeasured)"
        mbytes = f"{row['model_bytes']:,}" if row["model_bytes"] is not None else "—"
        hw = row["hardware_label"] or "— (pending)"
        lines.append(
            f"| {bt}{mode}{bt} | {matched} | {f1_col} | {d_fp32} | {d_mix} | {lat} | {mbytes} | {hw} |"
        )
    return "\n".join(lines)


def load_and_build_report(
    *,
    paired_path: Path = Path("results/paired.json"),
    extra_records_path: Path | None = None,
    include_pending_modes: Sequence[str] = ("qat_mixed_int8",),
) -> dict[str, Any]:
    """Load committed paired records (and optional extra mode records) and build report."""
    base = convert_paired_records(
        json.loads(paired_path.read_text(encoding="utf-8")),
        source_records=str(paired_path) if not paired_path.is_absolute() else f"results/{paired_path.name}",
    )
    if extra_records_path is not None and extra_records_path.exists():
        extra = json.loads(extra_records_path.read_text(encoding="utf-8"))
        base = merge_mode_records(base, extra, allow_overwrite=True)
    return build_precision_modes_report(
        base, include_pending_modes=include_pending_modes
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rebuild results/precision_modes.json and Markdown table (CPU, NumPy only)."
    )
    parser.add_argument("--paired", type=Path, default=Path("results/paired.json"))
    parser.add_argument(
        "--extra-records",
        type=Path,
        default=None,
        help="Optional results/precision_modes_records.json containing additional modes.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write results/precision_modes.json.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print the Markdown comparison table instead of JSON.",
    )
    parser.add_argument(
        "--no-pending",
        action="store_true",
        help="Omit unmeasured pending mode rows from the output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    pending = () if args.no_pending else ("qat_mixed_int8",)
    report = load_and_build_report(
        paired_path=args.paired,
        extra_records_path=args.extra_records,
        include_pending_modes=pending,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        print(render_markdown_table(report))
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
