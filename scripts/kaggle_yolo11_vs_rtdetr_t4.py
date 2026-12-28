#!/usr/bin/env python3
"""Emit and summarize a Kaggle Tesla T4 GPU benchmark comparing YOLO11n vs. RT-DETR-L.

Compares a CNN + NMS detector (`yolo11n.pt`) against an NMS-free Transformer detector
(`rtdetr-l.pt`) on identical `coco128` validation images (`imgsz=640`), measuring:
- `mAP@50`, `mAP@50-95`, parameter count, weights MB
- Warmup-excluded PyTorch CUDA FP32 & FP16 latency (`p50_ms`, `p95_ms`, `fps_p50`)
- Exported ONNX model size & ONNX Runtime latency (GPU EP when available, else CPU)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def summarize_pareto(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Annotate detector entries with Pareto-dominance status (higher mAP50-95, lower p50 ms)."""
    out: list[dict[str, Any]] = []
    for i, cur in enumerate(entries):
        cur_map = float(cur.get("map50_95", 0.0))
        cur_ms = float(cur.get("latency_p50_ms", float("inf")))
        dominated = False
        for j, other in enumerate(entries):
            if i == j:
                continue
            oth_map = float(other.get("map50_95", 0.0))
            oth_ms = float(other.get("latency_p50_ms", float("inf")))
            if oth_map >= cur_map and oth_ms <= cur_ms and (oth_map > cur_map or oth_ms < cur_ms):
                dominated = True
                break
        out.append({**cur, "pareto_optimal": not dominated})
    out.sort(key=lambda e: (not bool(e["pareto_optimal"]), float(e.get("latency_p50_ms", 1e9))))
    return out


def emit_kaggle_kernel(
    out_dir: Path,
    *,
    kernel_slug: str = "yolo11-vs-rtdetr-edge-pareto-t4",
) -> Path:
    kdir = out_dir / "kaggle_kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "id": f"lyftium/{kernel_slug}",
        "title": "YOLO11 vs RTDETR Edge Pareto T4",
        "code_file": "bench_yolo11_vs_rtdetr_t4.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    script = '''"""Self-contained Kaggle Tesla T4 benchmark: YOLO11n (CNN+NMS) vs. RT-DETR-L (Transformer, NMS-free)."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _ensure_deps() -> None:
    for pkg in ("ultralytics", "onnx", "onnxruntime-gpu"):
        try:
            __import__(pkg.split("-")[0] if pkg != "onnxruntime-gpu" else "onnxruntime")
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def _latency_summary(samples_ms: list[float]) -> dict[str, float]:
    s = sorted(samples_ms)
    n = len(s)
    p50 = float(statistics.median(s))
    p95 = s[min(n - 1, int(round(0.95 * (n - 1))))]
    return {
        "n_iters": n,
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "fps_p50": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
    }


def _bench_pytorch(model_path: str, *, half: bool, warmup: int = 10, iters: int = 40) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    is_rtdetr = "rtdetr" in model_path.lower()
    if is_rtdetr:
        from ultralytics import RTDETR

        det = RTDETR(model_path)
    else:
        det = YOLO(model_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = det.model.to(device).eval()
    dtype = torch.float16 if (half and device.type == "cuda") else torch.float32
    if dtype == torch.float16:
        net = net.half()

    x = torch.randn(1, 3, 640, 640, device=device, dtype=dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else None
    )
    out = _latency_summary(samples)
    out["dtype"] = "fp16" if dtype == torch.float16 else "fp32"
    out["peak_cuda_mb"] = peak_mb
    return out


def _bench_onnx(onnx_path: Path, *, warmup: int = 8, iters: int = 30) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    active_eps = sess.get_providers()
    inp = sess.get_inputs()[0]
    x = np.random.randn(1, 3, 640, 640).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {inp.name: x})
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        samples.append((time.perf_counter() - t0) * 1000.0)
    out = _latency_summary(samples)
    out["providers"] = active_eps
    out["onnx_mb"] = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3)
    return out


def _eval_one(weights_name: str, arch_label: str) -> dict[str, Any]:
    import torch
    from ultralytics import RTDETR, YOLO

    is_rtdetr = "rtdetr" in weights_name.lower()
    det = RTDETR(weights_name) if is_rtdetr else YOLO(weights_name)
    params = sum(p.numel() for p in det.model.parameters())
    wpath = Path(weights_name)
    weights_mb = round(wpath.stat().st_size / (1024.0 * 1024.0), 3) if wpath.is_file() else None

    val_res = det.val(data="coco128.yaml", imgsz=640, device=0 if torch.cuda.is_available() else "cpu", verbose=False)
    box = val_res.box
    map50 = round(float(box.map50), 4)
    map50_95 = round(float(box.map), 4)

    pt_fp32 = _bench_pytorch(weights_name, half=False)
    pt_fp16 = _bench_pytorch(weights_name, half=True) if torch.cuda.is_available() else None

    onnx_info: dict[str, Any] = {"available": False}
    try:
        exported = det.export(format="onnx", imgsz=640, opset=17, simplify=False)
        op = Path(str(exported))
        if op.is_file():
            onnx_info = _bench_onnx(op)
            onnx_info["available"] = True
    except (RuntimeError, ValueError, OSError) as exc:
        onnx_info = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "model": weights_name,
        "architecture": arch_label,
        "nms_free": is_rtdetr,
        "params": int(params),
        "weights_mb": weights_mb,
        "coco128_map50": map50,
        "coco128_map50_95": map50_95,
        "pytorch_fp32": pt_fp32,
        "pytorch_fp16": pt_fp16,
        "onnx": onnx_info,
    }


def main() -> None:
    os.environ["WANDB_DISABLED"] = "true"
    _ensure_deps()
    import torch

    models = [
        ("yolo11n.pt", "CNN + NMS"),
        ("rtdetr-l.pt", "Hybrid Transformer (NMS-free)"),
    ]
    results: list[dict[str, Any]] = []
    for weights, arch in models:
        print(f"=== Evaluating {weights} ({arch}) ===")
        res = _eval_one(weights, arch)
        print(json.dumps(res, indent=2))
        results.append(res)

    receipt = {
        "schema": "yolo_edge_bench.yolo11_vs_rtdetr_t4.v1",
        "cuda_available": torch.cuda.is_available(),
        "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "dataset": "coco128",
        "imgsz": 640,
        "results": results,
        "note": "Evaluated on coco128 (128-image smoke validation split, not COCO val2017); latencies exclude warmup.",
    }
    Path("/kaggle/working/yolo11_vs_rtdetr_t4.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("RECEIPT:", json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
'''
    (kdir / "bench_yolo11_vs_rtdetr_t4.py").write_text(script, encoding="utf-8")
    return kdir


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit Kaggle T4 YOLO11n vs RT-DETR-L Pareto kernel.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--emit-kaggle-kernel", action="store_true")
    args = parser.parse_args()

    if args.emit_kaggle_kernel:
        kdir = emit_kaggle_kernel(args.out_dir)
        print(json.dumps({"kaggle_kernel_dir": str(kdir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
