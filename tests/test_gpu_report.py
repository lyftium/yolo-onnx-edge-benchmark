"""Check the published T4 results against the paired evaluation manifest."""

import json
from pathlib import Path
from statistics import median, quantiles

import pytest

results = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize(
    "name,p50,p95,slow",
    [("fp32", 1.700, 1.715, [0] * 5), ("fp16_allowed", 1.375, 2.478, [47, 0, 0, 0, 0])],
)
def test_gpu_report(name, p50, p95, slow):
    data = json.loads((results / "tensorrt.json").read_text())
    reference = json.loads((results / "paired.json").read_text())["records"][:64]
    assert data["ids"] == [row["image_id"] for row in reference]
    assert len(set(data["ids"])) == 64
    times = data["runs"][name]
    assert len(times) == 320 and all(0 < t < float("inf") for t in times)
    assert round(median(times), 3) == p50
    assert round(quantiles(times, n=100, method="inclusive")[94], 3) == p95
    assert [sum(t > 2 for t in times[i : i + 64]) for i in range(0, 320, 64)] == slow
    counts = data["counts"][name]
    assert counts == data["counts"]["fp32"]
    assert list(map(sum, zip(*counts))) == [171, 62, 269]
    for row, (tp, fp, fn) in zip(reference, counts, strict=True):
        assert min(tp, fp, fn) >= 0 and tp + fn == row["objects"]
