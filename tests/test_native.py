from pathlib import Path
import json
import runpy

import pytest

root = Path(__file__).resolve().parents[1]
summarize = runpy.run_path(str(root / "cpp/report.py"))["summarize"]


def records(name):
    return json.loads((root / "results" / name).read_text())["records"]


@pytest.mark.parametrize(
    "mode,matched,within", [("fp32", 1341, 0), ("mixed_int8", 1166, 495)]
)
def test_native_counts(mode, matched, within):
    summary = summarize(records("native_cpu.json"), records("paired.json"), mode)
    assert not summary["changed"]
    assert summary["matched"] == matched
    assert summary["within"][60] == within


@pytest.mark.parametrize("fault", ["duplicate", "invalid_time", "missing"])
def test_invalid_replay(fault):
    rows = records("native_cpu.json")
    if fault == "missing":
        rows.pop()
    elif fault == "invalid_time":
        rows[1]["fp32"]["ms"] = float("nan")
    else:
        rows[1] = rows[0]
    with pytest.raises(ValueError):
        summarize(rows, records("paired.json"), "fp32")
