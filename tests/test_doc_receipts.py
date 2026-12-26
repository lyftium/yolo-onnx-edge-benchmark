"""Keep published p99 figures, Evidence links and hardware caveats tied to committed receipts."""

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _p99(values):
    return f"{float(np.percentile(values, 99)):.3f}"


def _records(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))["records"]


def test_published_p99_matches_committed_receipts():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    native_doc = (ROOT / "docs" / "native.md").read_text(encoding="utf-8")
    gpu_doc = (ROOT / "docs" / "gpu.md").read_text(encoding="utf-8")
    paired_doc = (ROOT / "docs" / "paired-coco.md").read_text(encoding="utf-8")
    modes_doc = (ROOT / "docs" / "precision-modes.md").read_text(encoding="utf-8")

    native = _records("native_cpu.json")
    for mode, label in (("fp32", "FP32"), ("mixed_int8", "Mixed INT8")):
        p99 = _p99([row[mode]["ms"] for row in native])
        row = next(line for line in native_doc.splitlines() if line.startswith(f"| {label} |"))
        assert f"| {p99} ms |" in row, (label, p99)
    mixed_p99 = _p99([r["mixed_int8"]["ms"] for r in native])
    fp32_p99 = _p99([r["fp32"]["ms"] for r in native])
    assert f"{mixed_p99} ms for mixed INT8 and {fp32_p99} ms for FP32" in readme

    runs = json.loads((RESULTS / "tensorrt.json").read_text(encoding="utf-8"))["runs"]
    t_fp32, t_fp16 = _p99(runs["fp32"]), _p99(runs["fp16_allowed"])
    assert f"99th percentile from {t_fp32} to {t_fp16} ms" in readme
    for label, p99 in (("FP32", t_fp32), ("FP16 allowed", t_fp16)):
        row = next(line for line in gpu_doc.splitlines() if line.startswith(f"| {label} |"))
        assert f"| {p99} ms |" in row, (label, p99)

    paired = _records("paired.json")
    for mode, label in (("fp32", "FP32"), ("mixed_int8", "INT8, FP32 head"), ("full_int8", "Full INT8")):
        p99 = _p99([row[mode]["ms"] for row in paired])
        row = next(line for line in paired_doc.splitlines() if line.startswith(f"| {label} |"))
        assert row.rstrip().endswith(f"| {p99} |"), (label, p99, row)

    modes = _records("precision_modes_records.json")
    for mode in ("fp32", "ptq_mixed_int8", "ptq_full_int8"):
        p99 = _p99([row[mode]["ms"] for row in modes if mode in row])
        assert f"`{mode}` {p99} ms" in modes_doc, (mode, p99)


def test_evidence_table_lists_existing_receipts():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    evidence = readme.split("## Evidence", 1)[1].split("\n---", 1)[0]
    listed = re.findall(r"\]\((results/[^)]+\.json)\)", evidence)
    for required in (
        "results/paired.json",
        "results/paired_summary.json",
        "results/native_cpu.json",
        "results/tensorrt.json",
        "results/precision_modes.json",
    ):
        assert required in listed, required
    for rel in listed:
        assert (ROOT / rel).is_file(), rel


def test_hardware_caveats_acknowledge_measured_tensorrt():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    demo = (ROOT / "docs" / "DEMO.md").read_text(encoding="utf-8")
    assert "TensorRT FP16 & calibrated INT8 numbers will differ" not in readme
    assert "Jetson / TensorRT numbers were not measured here" not in demo
    for text in (readme, demo):
        assert "TensorRT INT8 and Jetson hardware were not measured" in text
        assert "results/tensorrt.json" in text
