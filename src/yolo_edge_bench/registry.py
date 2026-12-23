"""Deterministic model lifecycle registry & automated promotion gate for edge CV artifacts.

Evaluates benchmark receipts (`results/edge_benchmark.json`) across code/config/hardware
fingerprints and promotes or blocks each exported runtime variant (`sandbox_rejected` vs
`candidate_verified`) based on explicit latency, speedup, and box-IoU parity gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_GATES: dict[int, dict[str, float]] = {
    640: {
        "min_recall_vs_ref": 1.0,
        "min_mean_iou": 0.95,
        "max_p50_ms": 35.0,
        "min_speedup_vs_pt": 2.0,
    },
    320: {
        "min_recall_vs_ref": 1.0,
        "min_mean_iou": 0.95,
        "max_p50_ms": 10.0,
        "min_speedup_vs_pt": 2.5,
    },
}


def config_fingerprint(benchmark_data: dict[str, Any]) -> str:
    """Stable SHA-256 fingerprint over model, hardware, runtime versions, and eval config."""
    canonical = json.dumps(
        {
            "model": benchmark_data.get("model"),
            "hardware": benchmark_data.get("hardware"),
            "versions": benchmark_data.get("versions"),
            "config": benchmark_data.get("config"),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def evaluate_promotion_registry(
    benchmark_data: dict[str, Any],
    *,
    strict_boxes: bool = False,
    gates_by_imgsz: dict[int, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate every measured backend and produce a traceable lifecycle registry."""
    gates = gates_by_imgsz or DEFAULT_GATES
    fingerprint = config_fingerprint(benchmark_data)
    entries: list[dict[str, Any]] = []

    for res in benchmark_data.get("resolutions", []):
        imgsz = int(res["imgsz"])
        gate = gates.get(
            imgsz,
            {
                "min_recall_vs_ref": 1.0,
                "min_mean_iou": 0.95,
                "max_p50_ms": 50.0,
                "min_speedup_vs_pt": 1.5,
            },
        )
        backends = res.get("backends", [])
        pt_row = next((b for b in backends if b.get("backend") == "pytorch_cpu_fp32"), None)
        pt_p50 = float(pt_row["p50_ms"]) if pt_row and pt_row.get("p50_ms") else None

        for row in backends:
            name = str(row.get("backend", ""))
            if name == "pytorch_cpu_fp32":
                entries.append(
                    {
                        "id": f"{benchmark_data.get('model')}@{imgsz}:{name}",
                        "imgsz": imgsz,
                        "backend": name,
                        "precision": row.get("precision"),
                        "stage": "reference_baseline",
                        "p50_ms": row.get("p50_ms"),
                        "fps_p50": row.get("fps_p50"),
                        "size_mb": row.get("size_mb"),
                        "speedup_vs_pt": 1.0,
                        "recall_vs_ref": 1.0,
                        "mean_matched_iou": 1.0,
                        "failed_gates": [],
                    }
                )
                continue

            failed: list[str] = []
            if row.get("error"):
                failed.append(f"runtime_error:{row['error']}")
                recall, mean_iou, p50_ms, speedup = 0.0, 0.0, None, 0.0
            else:
                parity = row.get("detection_parity") or {}
                recall = float(parity.get("recall_vs_ref", 0.0))
                mean_iou = float(parity.get("mean_matched_iou", 0.0))
                p50_ms = float(row["p50_ms"])
                speedup = round(pt_p50 / p50_ms, 2) if (pt_p50 and p50_ms > 0) else 0.0

                if strict_boxes:
                    counts = [parity.get(k) for k in ("ref_count", "cand_count", "matched_count")]
                    if any(type(n) is not int or n < 0 for n in counts):
                        failed.append("invalid_box_counts")
                    else:
                        ref, cand, matched = counts
                        if not ref or ref != res.get("reference_detections") or matched > min(ref, cand):
                            failed.append("inconsistent_box_counts")
                        else:
                            if matched < ref:
                                failed.append(f"missing_boxes={ref - matched}")
                            if matched < cand:
                                failed.append(f"extra_boxes={cand - matched}")
                        if not 0 <= mean_iou <= 1 or recall != 1.0:
                            failed.append("strict_parity_failed")
                if recall < gate["min_recall_vs_ref"]:
                    failed.append(f"recall_vs_ref={recall:.2f} < {gate['min_recall_vs_ref']:.2f}")
                if mean_iou < gate["min_mean_iou"]:
                    failed.append(f"mean_iou={mean_iou:.4f} < {gate['min_mean_iou']:.2f}")
                if p50_ms > gate["max_p50_ms"]:
                    failed.append(f"p50_ms={p50_ms:.2f} > {gate['max_p50_ms']:.1f}")
                if speedup < gate["min_speedup_vs_pt"]:
                    failed.append(f"speedup={speedup:.2f}x < {gate['min_speedup_vs_pt']:.2f}x")

            entries.append(
                {
                    "id": f"{benchmark_data.get('model')}@{imgsz}:{name}",
                    "imgsz": imgsz,
                    "backend": name,
                    "precision": row.get("precision"),
                    "stage": "candidate_verified" if not failed else "sandbox_rejected",
                    "p50_ms": p50_ms,
                    "fps_p50": row.get("fps_p50"),
                    "size_mb": row.get("size_mb"),
                    "speedup_vs_pt": speedup,
                    "recall_vs_ref": recall,
                    "mean_matched_iou": mean_iou,
                    "failed_gates": failed,
                }
            )

    promoted = [e["id"] for e in entries if e["stage"] == "candidate_verified"]
    rejected = [e["id"] for e in entries if e["stage"] == "sandbox_rejected"]
    return {
        "schema": "lyftium.edge_model_registry.v1",
        **({"box_policy": "exact_nonempty"} if strict_boxes else {}),
        "model": benchmark_data.get("model"),
        "config_sha256": fingerprint,
        "hardware": benchmark_data.get("hardware"),
        "versions": benchmark_data.get("versions"),
        "gates": {str(k): v for k, v in gates.items()},
        "summary": {
            "total_evaluated": len(entries),
            "promoted_candidates": len(promoted),
            "rejected_sandbox": len(rejected),
        },
        "entries": entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-boxes", action="store_true",
                        help="Require complete, nonempty one-to-one box agreement with FP32.")
    parser.add_argument("--input", type=Path, default=Path("results/edge_benchmark.json"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    bench = json.loads(args.input.read_text(encoding="utf-8"))
    if args.out is None:
        args.out = Path("results/model_registry_strict.json" if args.strict_boxes else "results/model_registry.json")
    registry = evaluate_promotion_registry(bench, strict_boxes=args.strict_boxes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.out} (config_sha256={registry['config_sha256']}, "
        f"promoted={registry['summary']['promoted_candidates']}, "
        f"rejected={registry['summary']['rejected_sandbox']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
