"""Check matched replay runs before comparing GPU latency by engine order."""

import json
import statistics
from pathlib import Path
import sys
import math


def compare(a, b):
    for key in ("ids", "model_sha256", "pixels_sha256", "device", "torch", "trt"):
        if not a.get(key) or a[key] != b.get(key):
            raise ValueError(f"Missing or different {key}")
    if (
        a.get("board") != b.get("board")
        or len(a["ids"]) != 64
        or len(set(a["ids"])) != 64
    ):
        raise ValueError("Board or IDs mismatch")
    modes = ["fp32", "fp16_allowed"]
    if a["order"] != modes or b["order"] != modes[::-1]:
        raise ValueError("Supply forward then reverse runs")
    result = {}
    for mode in modes:
        runs = []
        for r in (a, b):
            ts = r["runs"][mode]
            if len(ts) != 320 or not all(math.isfinite(x) and x > 0 for x in ts):
                raise ValueError("Expected 320 positive finite timings")
            if len(r["counts"][mode]) != 64:
                raise ValueError("Need per-image scores")
            runs.append(
                {
                    "median_ms": statistics.median(ts),
                    "p95_ms": statistics.quantiles(ts, n=100, method="inclusive")[94],
                    "pass_medians_ms": [
                        statistics.median(ts[i : i + 64]) for i in range(0, 320, 64)
                    ],
                }
            )
        result[mode] = {
            "forward": runs[0],
            "reverse": runs[1],
            "counts_changed_images": sum(
                x != y
                for x, y in zip(a["counts"][mode], b["counts"][mode], strict=True)
            ),
        }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            compare(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])), indent=2
        )
    )
