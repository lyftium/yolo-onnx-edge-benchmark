"""Reproducible PyTorch vs. ONNX Runtime (FP32 / INT8 PTQ / CoreML) edge benchmark.

Measures artifact footprint, warmup-excluded p50/p95 latency, throughput (FPS),
tensor cosine similarity, and NMS box-IoU parity against the PyTorch FP32 reference.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np


def summarize_latencies(samples_ms: list[float]) -> dict[str, float]:
    """Compute robust latency and FPS summary statistics from millisecond samples."""
    if not samples_ms:
        raise ValueError("samples_ms must be non-empty")
    arr = np.asarray(samples_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean = float(np.mean(arr))
    return {
        "n_iters": int(arr.size),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "mean_ms": round(mean, 3),
        "fps_p50": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
    }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two equal-shaped float arrays."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    if va.shape != vb.shape:
        raise ValueError(f"Shape mismatch: {va.shape} vs {vb.shape}")
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 1.0 if np.allclose(va, vb) else 0.0
    return float(np.dot(va, vb) / denom)


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU for two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    order = np.argsort(scores)[::-1].tolist()
    keep: list[int] = []
    while order:
        idx = order.pop(0)
        keep.append(idx)
        order = [j for j in order if box_iou(boxes[idx], boxes[j]) < iou_thresh]
    return keep


def decode_yolo_detections(
    raw_output: np.ndarray,
    *,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    channels_first: bool = True,
) -> list[dict[str, Any]]:
    """Decode Ultralytics YOLOv8/YOLO11 raw [1, 4+C, N] (channels_first=True) or [1, N, 4+C]."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D/3D YOLO head output, got shape {arr.shape}")
    if channels_first:
        arr = arr.T
    if arr.shape[1] < 5:
        raise ValueError(f"Expected at least 5 channels (xywh+cls), got {arr.shape}")

    xywh = arr[:, :4]
    cls_scores = arr[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(arr.shape[0]), cls_ids]
    mask = confs >= conf_thresh
    if not np.any(mask):
        return []

    xywh = xywh[mask]
    confs = confs[mask]
    cls_ids = cls_ids[mask]
    x1 = xywh[:, 0] - xywh[:, 2] / 2.0
    y1 = xywh[:, 1] - xywh[:, 3] / 2.0
    x2 = xywh[:, 0] + xywh[:, 2] / 2.0
    y2 = xywh[:, 1] + xywh[:, 3] / 2.0
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    kept: list[dict[str, Any]] = []
    for cid in sorted(set(int(c) for c in cls_ids)):
        idxs = np.where(cls_ids == cid)[0]
        rel_keep = _nms(boxes[idxs], confs[idxs], iou_thresh=iou_thresh)
        for rk in rel_keep:
            i = int(idxs[rk])
            kept.append(
                {
                    "class_id": cid,
                    "conf": round(float(confs[i]), 4),
                    "xyxy": [round(float(v), 2) for v in boxes[i].tolist()],
                }
            )
    kept.sort(key=lambda d: d["conf"], reverse=True)
    return kept


def detection_parity(
    ref_dets: list[dict[str, Any]],
    cand_dets: list[dict[str, Any]],
    *,
    iou_match_thresh: float = 0.50,
) -> dict[str, Any]:
    """Compare candidate detections against reference detections by class and greedy IoU."""
    if not ref_dets:
        return {
            "ref_count": 0,
            "cand_count": len(cand_dets),
            "matched_count": 0,
            "recall_vs_ref": 1.0 if not cand_dets else 0.0,
            "mean_matched_iou": 1.0 if not cand_dets else 0.0,
        }

    used: set[int] = set()
    matched_ious: list[float] = []
    for rd in ref_dets:
        best_iou = 0.0
        best_idx = -1
        for idx, cd in enumerate(cand_dets):
            if idx in used or cd["class_id"] != rd["class_id"]:
                continue
            iou = box_iou(np.asarray(rd["xyxy"]), np.asarray(cd["xyxy"]))
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_match_thresh:
            used.add(best_idx)
            matched_ious.append(best_iou)

    return {
        "ref_count": len(ref_dets),
        "cand_count": len(cand_dets),
        "matched_count": len(matched_ious),
        "recall_vs_ref": round(len(matched_ious) / len(ref_dets), 4),
        "mean_matched_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
    }


def _load_input_tensor(imgsz: int, image_path: Path | None) -> tuple[np.ndarray, str]:
    """Load and letterbox-resize a real image (or Ultralytics bus.jpg) into NCHW FP32 [0,1]."""
    import cv2

    if image_path is None:
        import ultralytics

        candidate = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"
        if candidate.is_file():
            image_path = candidate

    if image_path is not None and image_path.is_file():
        bgr = cv2.imread(str(image_path))
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            arr = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            return np.ascontiguousarray(arr), image_path.name

    rng = np.random.default_rng(42)
    arr = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)
    return np.ascontiguousarray(arr), "synthetic_seed42"


def _benchmark_ort(
    onnx_path: Path,
    inp: np.ndarray,
    provider: str,
    *,
    warmup: int,
    iters: int,
    threads: int,
) -> tuple[dict[str, float], np.ndarray]:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=[provider])
    input_name = sess.get_inputs()[0].name

    out = None
    for _ in range(warmup):
        out = sess.run(None, {input_name: inp})[0]
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = sess.run(None, {input_name: inp})[0]
        samples.append((time.perf_counter() - t0) * 1000.0)
    assert out is not None
    return summarize_latencies(samples), np.asarray(out, dtype=np.float32)


def run_benchmark(
    *,
    model_name: str = "yolo11n.pt",
    imgsz_list: list[int] | None = None,
    warmup: int = 5,
    iters: int = 30,
    threads: int = 4,
    work_dir: Path = Path("artifacts"),
    image_path: Path | None = None,
) -> dict[str, Any]:
    """Export YOLO to ONNX FP32 + INT8 dynamic PTQ and measure latency & parity."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process
    import torch
    from ultralytics import YOLO

    from yolo_edge_bench.tracker import benchmark_tracker_occlusion

    imgsz_list = imgsz_list or [640, 320]
    work_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    available_providers = ort.get_available_providers()

    yolo = YOLO(model_name)
    pt_model = yolo.model.eval().cpu()
    pt_path = Path(yolo.ckpt_path) if getattr(yolo, "ckpt_path", None) else Path(model_name)
    pt_size_mb = round(pt_path.stat().st_size / (1024 * 1024), 2) if pt_path.is_file() else None

    resolutions: list[dict[str, Any]] = []
    for imgsz in imgsz_list:
        inp, input_source = _load_input_tensor(imgsz, image_path)
        inp_t = torch.from_numpy(inp)

        # 1. PyTorch CPU FP32 reference
        with torch.no_grad():
            ref_raw = None
            for _ in range(warmup):
                out_t = pt_model(inp_t)
                ref_raw = out_t[0] if isinstance(out_t, (tuple, list)) else out_t
            pt_samples: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                out_t = pt_model(inp_t)
                pt_samples.append((time.perf_counter() - t0) * 1000.0)
                ref_raw = out_t[0] if isinstance(out_t, (tuple, list)) else out_t
        assert ref_raw is not None
        ref_np = ref_raw.detach().cpu().numpy().astype(np.float32)
        ref_dets = decode_yolo_detections(ref_np, conf_thresh=0.25)

        # 2. Export ONNX FP32
        fp32_path = work_dir / f"{Path(model_name).stem}_{imgsz}_fp32.onnx"
        exported = YOLO(model_name).export(
            format="onnx",
            imgsz=imgsz,
            opset=17,
            simplify=False,
            dynamic=False,
        )
        Path(str(exported)).replace(fp32_path)
        onnx.checker.check_model(str(fp32_path))

        # 3. Pre-process, Dynamic INT8 PTQ & Static INT8 QDQ PTQ
        prep_path = work_dir / f"{Path(model_name).stem}_{imgsz}_prep.onnx"
        int8_dyn_path = work_dir / f"{Path(model_name).stem}_{imgsz}_int8_dyn.onnx"
        int8_qdq_path = work_dir / f"{Path(model_name).stem}_{imgsz}_int8_qdq.onnx"
        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
            quant_src = prep_path
        except Exception:
            quant_src = fp32_path
        quantize_dynamic(
            model_input=str(quant_src),
            model_output=str(int8_dyn_path),
            weight_type=QuantType.QUInt8,
        )

        # Build a small deterministic calibration batch (brightness/flip augmentations of input)
        tmp_sess = ort.InferenceSession(str(quant_src), providers=["CPUExecutionProvider"])
        cal_input_name = tmp_sess.get_inputs()[0].name
        cal_samples = [
            inp,
            np.clip(inp * 0.85, 0.0, 1.0).astype(np.float32),
            np.clip(inp * 1.15, 0.0, 1.0).astype(np.float32),
            np.ascontiguousarray(inp[:, :, :, ::-1]),
            np.ascontiguousarray(inp[:, :, ::-1, :]),
            np.clip(inp * 0.9 + 0.05, 0.0, 1.0).astype(np.float32),
        ]

        class _CalibReader(CalibrationDataReader):
            def __init__(self, samples: list[np.ndarray]) -> None:
                self._iter = iter([{cal_input_name: s} for s in samples])

            def get_next(self) -> dict[str, np.ndarray] | None:
                return next(self._iter, None)

        qdq_ready = False
        try:
            quantize_static(
                model_input=str(quant_src),
                model_output=str(int8_qdq_path),
                calibration_data_reader=_CalibReader(cal_samples),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
            )
            qdq_ready = int8_qdq_path.is_file()
        except Exception:
            qdq_ready = False

        # Mixed-precision Static INT8 QDQ: keep sensitive Detect/DFL head (/model.23/) in FP32
        int8_qdq_fp32_head_path = work_dir / f"{Path(model_name).stem}_{imgsz}_int8_qdq_fp32head.onnx"
        qdq_mixed_ready = False
        try:
            src_model = onnx.load(str(quant_src))
            head_nodes = [n.name for n in src_model.graph.node if "/model.23/" in n.name]
            if head_nodes:
                quantize_static(
                    model_input=str(quant_src),
                    model_output=str(int8_qdq_fp32_head_path),
                    calibration_data_reader=_CalibReader(cal_samples),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax,
                    nodes_to_exclude=head_nodes,
                )
                qdq_mixed_ready = int8_qdq_fp32_head_path.is_file()
        except Exception:
            qdq_mixed_ready = False

        backends: list[dict[str, Any]] = [
            {
                "backend": "pytorch_cpu_fp32",
                "precision": "FP32",
                "size_mb": pt_size_mb,
                **summarize_latencies(pt_samples),
                "max_abs_diff": 0.0,
                "cosine_sim": 1.0,
                "detection_parity": detection_parity(ref_dets, ref_dets),
            }
        ]

        candidates: list[tuple[str, str, Path, str]] = [
            ("onnxruntime_cpu_fp32", "FP32", fp32_path, "CPUExecutionProvider"),
            ("onnxruntime_cpu_int8_dynamic", "INT8-dynamic", int8_dyn_path, "CPUExecutionProvider"),
        ]
        if qdq_ready:
            candidates.append(
                ("onnxruntime_cpu_int8_static_qdq", "INT8-static-QDQ", int8_qdq_path, "CPUExecutionProvider")
            )
        if qdq_mixed_ready:
            candidates.append(
                (
                    "onnxruntime_cpu_int8_qdq_fp32_head",
                    "INT8-QDQ (FP32 head)",
                    int8_qdq_fp32_head_path,
                    "CPUExecutionProvider",
                )
            )
        if "CoreMLExecutionProvider" in available_providers:
            candidates.append(
                ("onnxruntime_coreml_fp32", "FP32 (CoreML)", fp32_path, "CoreMLExecutionProvider")
            )

        for label, prec, path, provider in candidates:
            try:
                stats, cand_np = _benchmark_ort(
                    path,
                    inp,
                    provider,
                    warmup=warmup,
                    iters=iters,
                    threads=threads,
                )
                cand_dets = decode_yolo_detections(cand_np, conf_thresh=0.25)
                backends.append(
                    {
                        "backend": label,
                        "precision": prec,
                        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                        **stats,
                        "max_abs_diff": round(float(np.max(np.abs(ref_np - cand_np))), 5),
                        "cosine_sim": round(cosine_similarity(ref_np, cand_np), 6),
                        "detection_parity": detection_parity(ref_dets, cand_dets),
                    }
                )
            except Exception as exc:
                backends.append(
                    {
                        "backend": label,
                        "precision": prec,
                        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                        "error": str(exc),
                    }
                )

        resolutions.append(
            {
                "imgsz": imgsz,
                "input_source": input_source,
                "reference_detections": len(ref_dets),
                "backends": backends,
            }
        )

    return {
        "schema": "lyftium.yolo_edge_benchmark.v1",
        "model": model_name,
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "threads": threads,
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "available_ort_providers": available_providers,
        "config": {"warmup": warmup, "iters": iters},
        "tracker_benchmark": benchmark_tracker_occlusion(),
        "resolutions": resolutions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640, 320])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("results/edge_benchmark.json"))
    args = parser.parse_args(argv)

    result = run_benchmark(
        model_name=args.model,
        imgsz_list=args.imgsz,
        warmup=args.warmup,
        iters=args.iters,
        threads=args.threads,
        work_dir=args.work_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
