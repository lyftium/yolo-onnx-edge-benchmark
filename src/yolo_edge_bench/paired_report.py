"""Recalculate micro scores and paired image bootstrap intervals from saved counts."""

import json
from pathlib import Path

import numpy as np

from .labelled import CALIBRATION, EVALUATION, MODES, SHARD, WEIGHTS


def metrics(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    return np.stack(
        (
            tp / np.maximum(tp + fp, 1),
            tp / np.maximum(tp + fn, 1),
            2 * tp / np.maximum(2 * tp + fp + fn, 1),
        ),
        axis=-1,
    )


def summarize(data):
    rows = data["records"]
    ids = data["calibration_ids"] + [row["image_id"] for row in rows]
    if (
        len(set(ids)) != len(ids)
        or len(data["calibration_ids"]) != CALIBRATION
        or len(rows) != EVALUATION
        or data["shard_sha256"] != SHARD
        or data["weights_sha256"] != WEIGHTS
    ):
        raise ValueError("Unexpected inputs, incomplete split or overlapping images")
    counts = np.array([[row[k]["counts"] for k in MODES] for row in rows])
    latency = np.array([[row[k]["ms"] for k in MODES] for row in rows])
    if (
        counts.shape != (EVALUATION, len(MODES), 3)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or not np.isfinite(latency).all()
        or (latency <= 0).any()
        or not np.all(
            counts[:, :, 0] + counts[:, :, 2] == np.array([r["objects"] for r in rows])[:, None]
        )
    ):
        raise ValueError("Invalid count or latency")
    total = counts.sum(axis=0)
    observed = metrics(total)
    rng = np.random.default_rng(42)
    # Use the same resampled image indices for all three exports.
    boot = np.concatenate(
        [
            metrics(counts[rng.integers(len(rows), size=(100, len(rows)))].sum(axis=1))
            for _ in range(50)
        ]
    )
    result = {"images": len(rows), "objects": sum(row["objects"] for row in rows)}
    for j, key in enumerate(MODES):
        delta = boot[:, j, 2] - boot[:, 0, 2]
        result[key] = dict(
            tp_fp_fn=total[j].tolist(),
            precision=round(float(observed[j, 0]), 5),
            recall=round(float(observed[j, 1]), 5),
            f1=round(float(observed[j, 2]), 5),
            f1_delta_vs_fp32=round(float(observed[j, 2] - observed[0, 2]), 5),
            delta_ci95=np.percentile(delta, [2.5, 97.5]).round(5).tolist(),
            latency_ms_p50_p95=np.percentile(latency[:, j], [50, 95]).round(3).tolist(),
        )
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path("results/paired.json").read_text())), indent=2))
