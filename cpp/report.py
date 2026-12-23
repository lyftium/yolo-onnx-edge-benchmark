"""Summarize paired native results using only the standard library."""

import json
import statistics
from pathlib import Path


def summarize(records, reference, key):
    if len(records) != 512 or len(reference) != 512:
        raise ValueError("Expected 512 paired images")
    seen = set()
    times = []
    changed = []
    matched = 0
    for row, ref in zip(records, reference):
        uid = row["image_id"]
        if uid in seen or uid != ref["image_id"]:
            raise ValueError("Repeated or unpaired ID")
        seen.add(uid)
        ms = row[key]["ms"]
        if not 0 < ms < float("inf"):
            raise ValueError("Invalid duration")
        times.append(ms)
        tp, fp, fn = row[key]["counts"]
        if min(tp, fp, fn) < 0 or tp + fn != ref["objects"]:
            raise ValueError("Invalid counts")
        matched += tp
        if row[key]["counts"] != ref[key]["counts"]:
            changed.append(uid)
    return dict(
        matched=matched,
        changed=changed,
        p50=round(statistics.median(times), 2),
        p95=round(statistics.quantiles(times, n=100, method="inclusive")[94], 2),
        within={fps: sum(ms <= 1000 / fps for ms in times) for fps in (15, 24, 30, 60)},
    )


if __name__ == "__main__":
    native = json.loads(Path("results/native_cpu.json").read_text())
    ref = json.loads(Path("results/paired.json").read_text())
    for name in ("fp32", "mixed_int8"):
        print(name, summarize(native["records"], ref["records"], name))
