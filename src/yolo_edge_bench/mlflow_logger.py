"""MLflow-compatible experiment tracking & model-registry logger for edge CV receipts.

Converts verified benchmark receipts (`model_registry.json`, `distillation_benchmark.json`,
`cpp_tracker_benchmark.json`, `rust_tracker_benchmark.json`) into structured MLflow run
payloads carrying `config_sha256`, lifecycle stage tags (`sandbox_rejected` vs
`candidate_verified`), latency/IoU/accuracy metrics, and artifact paths.

Supports both:
  - `--dry-run --out results/mlflow_runs_export.json` (zero-dependency CI contract export)
  - Live MLflow logging (`--tracking-uri file:./mlruns`) when `mlflow` is installed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_mlflow_payload(
    registry_path: Path,
    *,
    distill_path: Path | None = None,
    cpp_tracker_path: Path | None = None,
    rust_tracker_path: Path | None = None,
    experiment_name: str = "yolo-onnx-edge-benchmark",
) -> dict[str, Any]:
    """Build deterministic MLflow run records from committed benchmark receipts."""
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    config_sha = str(reg.get("config_sha256", "unknown"))
    hardware = reg.get("hardware") or {}
    runs: list[dict[str, Any]] = []

    for entry in reg.get("entries", []):
        metrics: dict[str, float] = {}
        for key in ("p50_ms", "fps_p50", "size_mb", "speedup_vs_pt", "recall_vs_ref", "mean_matched_iou"):
            val = entry.get(key)
            if isinstance(val, (int, float)):
                metrics[key] = float(val)
        runs.append(
            {
                "run_name": str(entry["id"]),
                "tags": {
                    "config_sha256": config_sha,
                    "lifecycle_stage": str(entry["stage"]),
                    "backend": str(entry["backend"]),
                    "precision": str(entry.get("precision", "")),
                    "hardware": str(hardware.get("machine", "unknown")),
                },
                "params": {
                    "model": str(reg.get("model", "")),
                    "imgsz": str(entry.get("imgsz", "")),
                    "backend": str(entry["backend"]),
                    "precision": str(entry.get("precision", "")),
                },
                "metrics": metrics,
                "artifacts": [str(registry_path)],
            }
        )

    if distill_path is not None and distill_path.is_file():
        kd = json.loads(distill_path.read_text(encoding="utf-8"))
        cfg = kd.get("distillation_config") or {}
        for model_name, row in (kd.get("models") or {}).items():
            runs.append(
                {
                    "run_name": f"kd:{model_name}",
                    "tags": {
                        "config_sha256": config_sha,
                        "lifecycle_stage": "ablation_receipt",
                        "experiment_kind": "knowledge_distillation",
                    },
                    "params": {
                        "dataset": str((kd.get("dataset") or {}).get("name", "")),
                        "temperature": str(cfg.get("temperature", "")),
                        "alpha_kl": str(cfg.get("alpha_kl", "")),
                        "alpha_feat": str(cfg.get("alpha_feat", "")),
                    },
                    "metrics": {
                        "params": float(row["params"]),
                        "accuracy": float(row["accuracy"]),
                        "macro_f1": float(row["macro_f1"]),
                        "onnx_size_kb": float(row["onnx_size_kb"]),
                        "ort_cpu_p50_us": float(row["ort_cpu_p50_us"]),
                    },
                    "artifacts": [str(distill_path)],
                }
            )

    for label, trk_path in (("cpp17", cpp_tracker_path), ("rust", rust_tracker_path)):
        if trk_path is not None and trk_path.is_file():
            trk = json.loads(trk_path.read_text(encoding="utf-8"))
            runs.append(
                {
                    "run_name": f"tracker:{label}",
                    "tags": {
                        "config_sha256": config_sha,
                        "lifecycle_stage": "candidate_verified",
                        "experiment_kind": "kalman_tracker",
                        "language": str(trk.get("language", label)),
                    },
                    "params": {
                        "n_frames": str(trk.get("n_frames", "")),
                        "n_targets": str(trk.get("n_targets", "")),
                        "occlusion_frames": str(trk.get("occlusion_frames", "")),
                    },
                    "metrics": {
                        "p50_us": float(trk["p50_us"]),
                        "p95_us": float(trk["p95_us"]),
                        "id_switches": float(trk["id_switches"]),
                        "track_recall": float(trk["track_recall"]),
                    },
                    "artifacts": [str(trk_path)],
                }
            )

    return {
        "schema": "lyftium.mlflow_runs_export.v1",
        "experiment_name": experiment_name,
        "config_sha256": config_sha,
        "run_count": len(runs),
        "runs": runs,
    }


def log_payload_to_mlflow(payload: dict[str, Any], tracking_uri: str) -> int:
    """Log every run in `payload` to a live MLflow tracking server or local file store."""
    import mlflow  # type: ignore[import-not-found]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(payload["experiment_name"])
    logged = 0
    for run in payload["runs"]:
        with mlflow.start_run(run_name=run["run_name"]):
            mlflow.set_tags(run["tags"])
            mlflow.log_params(run["params"])
            mlflow.log_metrics(run["metrics"])
            for artifact in run.get("artifacts", []):
                path = Path(artifact)
                if path.is_file():
                    mlflow.log_artifact(str(path))
        logged += 1
    return logged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("results/model_registry.json"))
    parser.add_argument("--distill", type=Path, default=Path("results/distillation_benchmark.json"))
    parser.add_argument("--cpp-tracker", type=Path, default=Path("results/cpp_tracker_benchmark.json"))
    parser.add_argument("--rust-tracker", type=Path, default=Path("results/rust_tracker_benchmark.json"))
    parser.add_argument("--experiment", type=str, default="yolo-onnx-edge-benchmark")
    parser.add_argument("--tracking-uri", type=str, default="file:./mlruns")
    parser.add_argument("--dry-run", action="store_true", help="Export JSON payload without requiring mlflow")
    parser.add_argument("--out", type=Path, default=Path("results/mlflow_runs_export.json"))
    args = parser.parse_args(argv)

    payload = build_mlflow_payload(
        args.registry,
        distill_path=args.distill,
        cpp_tracker_path=args.cpp_tracker,
        rust_tracker_path=args.rust_tracker,
        experiment_name=args.experiment,
    )
    if args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"Exported {payload['run_count']} MLflow-ready runs to {args.out} "
            f"(config_sha256={payload['config_sha256']})"
        )
        return 0

    logged = log_payload_to_mlflow(payload, args.tracking_uri)
    print(f"Logged {logged} runs to MLflow at {args.tracking_uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
