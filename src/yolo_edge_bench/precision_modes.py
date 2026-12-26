"""Precision-mode comparison protocol on the pinned 512-image COCO validation subset.

Extends yolo_edge_bench.labelled to evaluate additional quantization and
distillation exports (e.g. qat_mixed_int8, ptq_mixed_int8_finetuned,
ptq_dynamic_int8, kd_student_fp32, kd_student_mixed_int8) under the identical
preprocessing, decode, matching, and CPU timing protocol.

All heavy ML dependencies (onnx, onnxruntime, pyarrow, torch, ultralytics) are
imported lazily so unit tests and report generation run with NumPy only.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .benchmark import decode_yolo_detections
from .labelled import (
    CALIBRATION,
    EVALUATION,
    SHARD,
    SIZE,
    WEIGHTS,
    counts,
    prepare,
    verify,
)

SCHEMA_RECORDS = "lyftium.edge_precision_modes_records.v1"
HEAD_EXCLUSION_MARKER = "/model.23/"

CANONICAL_MODES: tuple[str, ...] = (
    "fp32",
    "ptq_mixed_int8",
    "ptq_full_int8",
    "qat_mixed_int8",
    "ptq_mixed_int8_finetuned",
    "ptq_dynamic_int8",
    "kd_student_fp32",
    "kd_student_mixed_int8",
)

# Maps legacy keys in results/paired.json to canonical precision_mode names.
PAIRED_KEY_TO_CANONICAL: dict[str, str] = {
    "fp32": "fp32",
    "full_int8": "ptq_full_int8",
    "mixed_int8": "ptq_mixed_int8",
}

DEFAULT_PAIRED_HARDWARE_LABEL = "Apple M1 Pro CPU, 2 intra-op threads"


@dataclass(frozen=True)
class TimingProtocol:
    """CPU timing protocol matching docs/paired-coco.md."""

    provider: str = "CPUExecutionProvider"
    intra_op_threads: int = 2
    inter_op_threads: int = 1
    allow_spinning: bool = False
    warmups: int = 5
    timed_calls_per_image: int = 1
    rotate_order_by_image: bool = True
    imgsz: int = SIZE
    conf_thresh: float = 0.25
    nms_iou: float = 0.45
    match_iou: float = 0.50


def default_hardware_label(intra_op_threads: int = 2) -> str:
    """Return an explicit CPU hardware label for the current host."""
    sys_name = platform.system() or "UnknownOS"
    machine = platform.machine() or "unknown"
    return f"{sys_name} {machine} CPU, {intra_op_threads} intra-op threads"


def validate_split_disjointness(
    calibration_ids: Sequence[int],
    evaluation_ids: Sequence[int],
    train_ids: Sequence[int] | None = None,
) -> None:
    """Verify strict disjointness between calibration, evaluation, and train splits."""
    cal_set = set(calibration_ids)
    eval_set = set(evaluation_ids)
    if len(cal_set) != len(calibration_ids):
        raise ValueError("Duplicate image IDs inside calibration split")
    if len(eval_set) != len(evaluation_ids):
        raise ValueError("Duplicate image IDs inside evaluation split")
    if cal_set & eval_set:
        raise ValueError(
            f"Calibration/evaluation overlap detected: {sorted(cal_set & eval_set)[:5]}"
        )
    if train_ids is not None:
        train_set = set(train_ids)
        if cal_set & train_set:
            raise ValueError(
                f"Train/calibration overlap detected: {sorted(cal_set & train_set)[:5]}"
            )
        if eval_set & train_set:
            raise ValueError(
                f"Train/evaluation overlap detected: {sorted(eval_set & train_set)[:5]}"
            )


def convert_paired_records(
    paired_data: dict[str, Any],
    *,
    hardware_label: str = DEFAULT_PAIRED_HARDWARE_LABEL,
    source_records: str = "results/paired.json",
) -> dict[str, Any]:
    """Normalize legacy results/paired.json into the multi-mode records shape.

    Does not modify results/paired.json or results/paired_summary.json.
    """
    cal_ids = list(paired_data["calibration_ids"])
    raw_records = paired_data["records"]
    eval_ids = [int(r["image_id"]) for r in raw_records]
    validate_split_disjointness(cal_ids, eval_ids)

    modes_meta: dict[str, dict[str, Any]] = {}
    for legacy_key, canon_key in PAIRED_KEY_TO_CANONICAL.items():
        if raw_records and legacy_key in raw_records[0]:
            modes_meta[canon_key] = {
                "hardware_label": hardware_label,
                "model_bytes": None,
                "source_records": source_records,
                "head_exclusions": (
                    int(paired_data.get("head_exclusions", 0))
                    if canon_key == "ptq_mixed_int8"
                    else 0
                ),
            }

    norm_records: list[dict[str, Any]] = []
    for row in raw_records:
        item: dict[str, Any] = {
            "image_id": int(row["image_id"]),
            "objects": int(row["objects"]),
        }
        for legacy_key, canon_key in PAIRED_KEY_TO_CANONICAL.items():
            if legacy_key in row:
                item[canon_key] = {
                    "counts": [int(x) for x in row[legacy_key]["counts"]],
                    "ms": float(row[legacy_key]["ms"]),
                }
        norm_records.append(item)

    return {
        "schema": SCHEMA_RECORDS,
        "shard_sha256": paired_data["shard_sha256"],
        "weights_sha256": paired_data["weights_sha256"],
        "calibration_ids": cal_ids,
        "protocol": asdict(TimingProtocol()),
        "modes": modes_meta,
        "records": norm_records,
    }


def merge_mode_records(
    base: dict[str, Any],
    addition: dict[str, Any],
    *,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Merge per-image mode records from two runs on the exact same 512 images."""
    if base["shard_sha256"] != addition["shard_sha256"]:
        raise ValueError("Shard SHA-256 mismatch between record files")
    if base["weights_sha256"] != addition["weights_sha256"]:
        raise ValueError("Weights SHA-256 mismatch between record files")
    if list(base["calibration_ids"]) != list(addition["calibration_ids"]):
        raise ValueError("Calibration IDs mismatch between record files")

    base_rows = base["records"]
    add_rows = addition["records"]
    if len(base_rows) != len(add_rows):
        raise ValueError(
            f"Evaluation length mismatch: {len(base_rows)} vs {len(add_rows)}"
        )

    merged_modes = dict(base.get("modes", {}))
    for mode_name, meta in addition.get("modes", {}).items():
        if mode_name in merged_modes and not allow_overwrite:
            raise ValueError(f"Mode {mode_name!r} already exists in base records")
        merged_modes[mode_name] = dict(meta)

    merged_records: list[dict[str, Any]] = []
    for b_row, a_row in zip(base_rows, add_rows, strict=True):
        if int(b_row["image_id"]) != int(a_row["image_id"]):
            raise ValueError(
                f"Image ID order mismatch: {b_row['image_id']} vs {a_row['image_id']}"
            )
        if int(b_row["objects"]) != int(a_row["objects"]):
            raise ValueError(
                f"Object count mismatch on image {b_row['image_id']}: "
                f"{b_row['objects']} vs {a_row['objects']}"
            )
        row = dict(b_row)
        for key, val in a_row.items():
            if key in ("image_id", "objects"):
                continue
            if key in row and not allow_overwrite:
                raise ValueError(f"Duplicate mode {key!r} on image {b_row['image_id']}")
            row[key] = val
        merged_records.append(row)

    return {
        "schema": SCHEMA_RECORDS,
        "shard_sha256": base["shard_sha256"],
        "weights_sha256": base["weights_sha256"],
        "calibration_ids": list(base["calibration_ids"]),
        "protocol": dict(base.get("protocol", asdict(TimingProtocol()))),
        "modes": merged_modes,
        "records": merged_records,
    }


def find_head_exclusion_nodes(
    node_names: Sequence[str], marker: str = HEAD_EXCLUSION_MARKER
) -> list[str]:
    """Return ONNX node names belonging to the detection head to keep in FP32."""
    excluded = [name for name in node_names if marker in name]
    if not excluded:
        raise ValueError(f"No detection head nodes found matching {marker!r}")
    return excluded


def quantize_onnx_static_qdq(
    fp32_onnx: Path,
    out_onnx: Path,
    calibration_samples: Sequence[np.ndarray],
    input_name: str,
    *,
    exclude_nodes: Sequence[str] = (),
) -> int:
    """Apply static MinMax QDQ PTQ (QUInt8 activations, QInt8 weights) and return bytes."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class _Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._iter = iter(calibration_samples)

        def get_next(self) -> dict[str, np.ndarray] | None:
            arr = next(self._iter, None)
            return None if arr is None else {input_name: arr}

    quantize_static(
        str(fp32_onnx),
        str(out_onnx),
        _Reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=list(exclude_nodes),
    )
    return int(out_onnx.stat().st_size)


def quantize_onnx_dynamic_int8(fp32_onnx: Path, out_onnx: Path) -> int:
    """Apply weight-only dynamic INT8 quantization and return file size in bytes."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        str(fp32_onnx),
        str(out_onnx),
        weight_type=QuantType.QUInt8,
    )
    return int(out_onnx.stat().st_size)


def run_precision_modes_benchmark(
    val_parquet: Path,
    weights_pt: Path,
    mode_exports: dict[str, Path],
    *,
    out_records: Path,
    hardware_label: str | None = None,
    protocol: TimingProtocol | None = None,
    extra_mode_meta: dict[str, dict[str, Any]] | None = None,
    train_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run paired 512-image CPU evaluation across one or more ONNX exports.

    Verifies pinned SHA-256 digests of val.parquet and yolo11n.pt, skips the
    first CALIBRATION (32) rows, rotates execution order across modes per image,
    and writes out_records.
    """
    import onnx
    import onnxruntime as ort
    import pyarrow.parquet as pq

    if not mode_exports:
        raise ValueError("At least one ONNX export must be provided")

    proto = protocol or TimingProtocol()
    hw_label = hardware_label or default_hardware_label(proto.intra_op_threads)
    verify(val_parquet, SHARD)
    verify(weights_pt, WEIGHTS)

    batches = pq.ParquetFile(val_parquet).iter_batches(batch_size=32)

    def _rows():
        for batch in batches:
            yield from batch.to_pylist()

    source = _rows()
    calibration_rows = [next(source) for _ in range(CALIBRATION)]
    cal_samples = [prepare(row)[0] for row in calibration_rows]
    cal_ids = [int(row["image_id"]) for row in calibration_rows]

    mode_names = list(mode_exports.keys())
    onnx_paths = [Path(mode_exports[m]) for m in mode_names]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = proto.intra_op_threads
    opts.inter_op_num_threads = proto.inter_op_threads
    opts.add_session_config_entry(
        "session.intra_op.allow_spinning", "1" if proto.allow_spinning else "0"
    )

    sessions = [
        ort.InferenceSession(str(p), opts, providers=[proto.provider])
        for p in onnx_paths
    ]
    input_names = [onnx.load(str(p)).graph.input[0].name for p in onnx_paths]

    for sess, key in zip(sessions, input_names, strict=True):
        for arr in cal_samples[: proto.warmups]:
            sess.run(None, {key: arr})

    seen = set(cal_ids)
    eval_ids: list[int] = []
    records: list[dict[str, Any]] = []
    n_modes = len(mode_names)

    for i in range(EVALUATION):
        row = next(source)
        uid = int(row["image_id"])
        if uid in seen:
            raise ValueError(f"Duplicate or calibration-overlapping image_id {uid}")
        seen.add(uid)
        eval_ids.append(uid)

        arr, classes, boxes = prepare(row)
        record: dict[str, Any] = {"image_id": uid, "objects": len(classes)}
        for j in range(n_modes):
            k = (i + j) % n_modes if proto.rotate_order_by_image else j
            t0 = time.perf_counter()
            raw = sessions[k].run(None, {input_names[k]: arr})[0]
            ms = (time.perf_counter() - t0) * 1000.0
            if raw.ndim != 3 or raw.shape[1] != 84 or not np.isfinite(raw).all():
                raise ValueError(
                    f"Invalid output tensor shape/values for mode {mode_names[k]}: {raw.shape}"
                )
            det = decode_yolo_detections(
                raw, conf_thresh=proto.conf_thresh, iou_thresh=proto.nms_iou
            )
            record[mode_names[k]] = {
                "counts": counts(det, classes, boxes),
                "ms": round(ms, 4),
            }
        records.append(record)
        if len(records) % 64 == 0:
            print(f"[precision_modes] evaluated {len(records)}/{EVALUATION}", flush=True)

    validate_split_disjointness(cal_ids, eval_ids, train_ids=train_ids)

    modes_meta: dict[str, dict[str, Any]] = {}
    for m, p in zip(mode_names, onnx_paths, strict=True):
        meta = {
            "hardware_label": hw_label,
            "model_bytes": int(p.stat().st_size),
            "source_records": str(out_records),
        }
        if extra_mode_meta and m in extra_mode_meta:
            meta.update(extra_mode_meta[m])
        modes_meta[m] = meta

    payload = {
        "schema": SCHEMA_RECORDS,
        "shard_sha256": SHARD,
        "weights_sha256": WEIGHTS,
        "calibration_ids": cal_ids,
        "protocol": asdict(proto),
        "platform": f"{platform.system()} {platform.machine()}",
        "onnxruntime": ort.__version__,
        "onnx": onnx.__version__,
        "modes": modes_meta,
        "records": records,
    }
    out_records.parent.mkdir(parents=True, exist_ok=True)
    out_records.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run or dry-run the P1-4 paired 512-image COCO precision-mode benchmark "
            "(CPU, rotated order, pinned SHA-256 inputs)."
        )
    )
    parser.add_argument("--val-parquet", type=Path, default=Path("val.parquet"))
    parser.add_argument("--weights", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["fp32", "ptq_mixed_int8", "ptq_full_int8"],
        help="Precision modes to export/evaluate.",
    )
    parser.add_argument(
        "--mode-onnx",
        action="append",
        default=[],
        metavar="MODE=PATH",
        help="Pre-exported ONNX path for a mode (repeatable, e.g. qat_mixed_int8=/var/tmp/.../qat.onnx).",
    )
    parser.add_argument(
        "--paired-records",
        type=Path,
        default=Path("results/paired.json"),
        help="Existing paired.json to merge with newly timed modes.",
    )
    parser.add_argument(
        "--hardware-label",
        type=str,
        default=None,
        help="Explicit hardware label for newly timed modes.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/var/tmp/p1-4-edge-quant/work"),
        help="Scratch directory for exported ONNX artifacts.",
    )
    parser.add_argument(
        "--out-records",
        type=Path,
        default=Path("results/precision_modes_records.json"),
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=Path("results/precision_modes.json"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved protocol and planned modes without downloading or running models.",
    )
    return parser


def _parse_mode_onnx_args(items: Sequence[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected MODE=PATH for --mode-onnx, got {item!r}")
        mode, path_str = item.split("=", 1)
        mode = mode.strip()
        if not mode:
            raise ValueError(f"Empty mode name in {item!r}")
        parsed[mode] = Path(path_str.strip())
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    proto = TimingProtocol()
    hw_label = args.hardware_label or default_hardware_label(proto.intra_op_threads)
    explicit_exports = _parse_mode_onnx_args(args.mode_onnx)

    if args.dry_run:
        plan = {
            "dry_run": True,
            "schema": SCHEMA_RECORDS,
            "dataset": {
                "shard_sha256": SHARD,
                "weights_sha256": WEIGHTS,
                "calibration_images": CALIBRATION,
                "evaluation_images": EVALUATION,
            },
            "protocol": asdict(proto),
            "hardware_label": hw_label,
            "modes": list(args.modes),
            "explicit_onnx": {k: str(v) for k, v in explicit_exports.items()},
            "paired_records": str(args.paired_records),
            "out_records": str(args.out_records),
            "out_summary": str(args.out_summary),
        }
        print(json.dumps(plan, indent=2))
        return 0

    import onnx
    import pyarrow.parquet as pq
    import torch
    import ultralytics

    verify(args.val_parquet, SHARD)
    verify(args.weights, WEIGHTS)
    torch.set_num_threads(proto.intra_op_threads)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    need_export = any(
        m in ("fp32", "ptq_full_int8", "ptq_mixed_int8", "ptq_dynamic_int8")
        and m not in explicit_exports
        for m in args.modes
    )
    mode_exports: dict[str, Path] = dict(explicit_exports)
    if need_export:
        batches = pq.ParquetFile(args.val_parquet).iter_batches(batch_size=32)
        cal_rows = []
        for batch in batches:
            for row in batch.to_pylist():
                cal_rows.append(row)
                if len(cal_rows) == CALIBRATION:
                    break
            if len(cal_rows) == CALIBRATION:
                break
        cal_samples = [prepare(r)[0] for r in cal_rows]

        fp_path = Path(
            ultralytics.YOLO(str(args.weights)).export(
                format="onnx",
                imgsz=SIZE,
                opset=17,
                simplify=False,
                dynamic=False,
                device="cpu",
            )
        )
        graph = onnx.load(str(fp_path)).graph
        input_name = graph.input[0].name
        head_nodes = find_head_exclusion_nodes([n.name for n in graph.node])

        if "fp32" in args.modes and "fp32" not in mode_exports:
            mode_exports["fp32"] = fp_path
        if "ptq_full_int8" in args.modes and "ptq_full_int8" not in mode_exports:
            out_p = args.work_dir / "ptq_full_int8.onnx"
            quantize_onnx_static_qdq(fp_path, out_p, cal_samples, input_name, exclude_nodes=())
            mode_exports["ptq_full_int8"] = out_p
        if "ptq_mixed_int8" in args.modes and "ptq_mixed_int8" not in mode_exports:
            out_p = args.work_dir / "ptq_mixed_int8.onnx"
            quantize_onnx_static_qdq(
                fp_path, out_p, cal_samples, input_name, exclude_nodes=head_nodes
            )
            mode_exports["ptq_mixed_int8"] = out_p
        if "ptq_dynamic_int8" in args.modes and "ptq_dynamic_int8" not in mode_exports:
            out_p = args.work_dir / "ptq_dynamic_int8.onnx"
            quantize_onnx_dynamic_int8(fp_path, out_p)
            mode_exports["ptq_dynamic_int8"] = out_p

    selected = {m: mode_exports[m] for m in args.modes if m in mode_exports}
    run_payload = run_precision_modes_benchmark(
        args.val_parquet,
        args.weights,
        selected,
        out_records=args.out_records,
        hardware_label=hw_label,
        protocol=proto,
    )

    if args.paired_records.exists():
        base = convert_paired_records(json.loads(args.paired_records.read_text(encoding="utf-8")))
        merged = merge_mode_records(base, run_payload, allow_overwrite=True)
        args.out_records.write_text(
            json.dumps(merged, separators=(",", ":")) + "\n", encoding="utf-8"
        )
        run_payload = merged

    from .precision_report import build_precision_modes_report

    summary = build_precision_modes_report(run_payload)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
