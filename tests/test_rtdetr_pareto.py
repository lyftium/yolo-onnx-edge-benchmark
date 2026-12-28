"""Tests for the Kaggle Tesla T4 YOLO11n vs. RT-DETR-L Pareto benchmark generator."""

from __future__ import annotations

import importlib.util
import json
import py_compile
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "kaggle_yolo11_vs_rtdetr_t4.py"


def _load_mod() -> Any:
    spec = importlib.util.spec_from_file_location("kaggle_yolo11_vs_rtdetr_t4", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_emit_kaggle_kernel_compiles(tmp_path: Path) -> None:
    out_dir = tmp_path / "rtdetr_out"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out-dir", str(out_dir), "--emit-kaggle-kernel"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    kdir = Path(payload["kaggle_kernel_dir"])
    meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "lyftium/yolo11-vs-rtdetr-edge-pareto-t4"
    assert meta["enable_gpu"] is True
    kernel_py = kdir / meta["code_file"]
    assert kernel_py.exists()
    py_compile.compile(str(kernel_py), doraise=True)


def test_summarize_pareto_marks_dominated_entry() -> None:
    mod = _load_mod()
    ranked = mod.summarize_pareto(
        [
            {"model": "fast_low", "map50_95": 0.40, "latency_p50_ms": 2.0},
            {"model": "dominated", "map50_95": 0.35, "latency_p50_ms": 4.0},
            {"model": "accurate_slow", "map50_95": 0.60, "latency_p50_ms": 12.0},
        ]
    )
    by_name = {r["model"]: r["pareto_optimal"] for r in ranked}
    assert by_name["fast_low"] is True
    assert by_name["accurate_slow"] is True
    assert by_name["dominated"] is False
