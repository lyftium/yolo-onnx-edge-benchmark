#!/usr/bin/env python3
"""Emit a Kaggle Tesla T4 satellite/IMINT benchmark on real NWPU VHR-10 imagery.

Trains and evaluates 3 detector architectures on an identical zero-leakage 80/20 split
of the 10-class NWPU VHR-10 overhead satellite dataset:
1. YOLO11n (CNN + NMS, edge model)
2. YOLO11m (CNN + NMS, mid-capacity CNN)
3. RT-DETR-L (Hybrid Transformer, NMS-free)

Also measures full-frame (640x640) vs. 2x2 overlapping tiled inference (20% overlap
+ class-aware cross-tile NMS) on held-out VHR satellite frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KERNEL_SCRIPT = '''"""Kaggle Tesla T4 real satellite/IMINT benchmark on NWPU VHR-10 (10 geospatial classes)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


NWPU_CLASSES: tuple[str, ...] = (
    "airplane",
    "ship",
    "storage_tank",
    "baseball_diamond",
    "tennis_court",
    "basketball_court",
    "ground_track_field",
    "harbor",
    "bridge",
    "vehicle",
)


def _ensure_deps() -> None:
    for pkg in ("ultralytics", "pillow"):
        mod = "PIL" if pkg == "pillow" else pkg
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def _parse_nwpu_gt_line(line: str) -> tuple[int, float, float, float, float] | None:
    """Parse `(x1,y1),(x2,y2),class_id` (1-indexed class_id 1..10)."""
    nums = re.findall(r"-?\\d+", line.strip())
    if len(nums) < 5:
        return None
    x1, y1, x2, y2, cls_1idx = [int(v) for v in nums[:5]]
    cls_id = cls_1idx - 1
    if cls_id < 0 or cls_id >= len(NWPU_CLASSES):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return cls_id, float(x1), float(y1), float(x2), float(y2)


def _build_nwpu_yolo_dataset(work_dir: Path, *, seed: int = 42) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    from PIL import Image

    input_root = Path("/kaggle/input")
    gt_dirs = [p for p in input_root.rglob("ground truth") if p.is_dir()]
    if not gt_dirs:
        raise FileNotFoundError("Could not locate NWPU VHR-10 ground truth directory")
    gt_dir = gt_dirs[0]

    # Index positive image files by stem
    pos_dirs = [p for p in gt_dir.parent.rglob("*positive*") if p.is_dir()]
    search_root = pos_dirs[0] if pos_dirs else gt_dir.parent
    img_by_stem: dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for img_p in search_root.rglob(ext):
            img_by_stem[img_p.stem] = img_p

    records: list[dict[str, Any]] = []
    for txt_p in sorted(gt_dir.glob("*.txt")):
        img_p = img_by_stem.get(txt_p.stem)
        if img_p is None:
            continue
        boxes = []
        for raw_line in txt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parsed = _parse_nwpu_gt_line(raw_line)
            if parsed is not None:
                boxes.append(parsed)
        if not boxes:
            continue
        with Image.open(img_p) as im:
            w, h = im.size
        sha16 = hashlib.sha256(img_p.read_bytes()).hexdigest()[:16]
        records.append({"stem": txt_p.stem, "path": img_p, "width": w, "height": h, "boxes": boxes, "sha16": sha16})

    if len(records) < 100:
        raise RuntimeError(f"Expected ~650 positive NWPU VHR-10 images, found {len(records)}")

    rng = random.Random(seed)
    rng.shuffle(records)
    n_val = max(1, int(round(len(records) * 0.2)))
    val_recs = records[:n_val]
    train_recs = records[n_val:]

    tr_shas = {r["sha16"] for r in train_recs}
    va_shas = {r["sha16"] for r in val_recs}
    overlap = tr_shas & va_shas
    assert len(overlap) == 0, f"Duplicate image leakage across train/val: {overlap}"

    ds_dir = work_dir / "nwpu_yolo"
    for split, recs in (("train", train_recs), ("val", val_recs)):
        (ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in recs:
            dst_img = ds_dir / "images" / split / r["path"].name
            shutil.copy2(r["path"], dst_img)
            w, h = float(r["width"]), float(r["height"])
            lines = []
            for cls_id, x1, y1, x2, y2 in r["boxes"]:
                cx = max(0.0, min(1.0, ((x1 + x2) * 0.5) / w))
                cy = max(0.0, min(1.0, ((y1 + y2) * 0.5) / h))
                nw = max(1e-4, min(1.0, (x2 - x1) / w))
                nh = max(1e-4, min(1.0, (y2 - y1) / h))
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            (ds_dir / "labels" / split / f"{r['stem']}.txt").write_text("\\n".join(lines) + "\\n", encoding="utf-8")

    yaml_path = ds_dir / "nwpu.yaml"
    yaml_lines = [
        f"path: {ds_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(NWPU_CLASSES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(NWPU_CLASSES)]
    yaml_path.write_text("\\n".join(yaml_lines) + "\\n", encoding="utf-8")

    val_gt = sum(len(r["boxes"]) for r in val_recs)
    val_small = sum(1 for r in val_recs for (_, x1, y1, x2, y2) in r["boxes"] if (x2 - x1) * (y2 - y1) < 32.0 * 32.0)
    manifest_sha = hashlib.sha256(
        json.dumps({"train": sorted(r["stem"] for r in train_recs), "val": sorted(r["stem"] for r in val_recs)}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    info = {
        "train_images": len(train_recs),
        "val_images": len(val_recs),
        "train_gt_boxes": sum(len(r["boxes"]) for r in train_recs),
        "val_gt_boxes": val_gt,
        "val_small_gt_boxes_lt_32sq": val_small,
        "image_sha_overlap": len(overlap),
        "zero_leakage": len(overlap) == 0,
        "num_classes": len(NWPU_CLASSES),
        "classes": list(NWPU_CLASSES),
        "split_manifest_sha256": manifest_sha,
    }
    print(f"[data] NWPU VHR-10 split ready: {info}", flush=True)
    return yaml_path, info, val_recs


def _profile_latency(model_path: str, *, is_rtdetr: bool, imgsz: int = 640) -> dict[str, Any]:
    import torch
    from ultralytics import RTDETR, YOLO

    det = RTDETR(model_path) if is_rtdetr else YOLO(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = det.model.to(device).eval()
    if device.type == "cuda":
        net = net.half()
    x = torch.randn(1, 3, imgsz, imgsz, device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    with torch.no_grad():
        for _ in range(10):
            _ = net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples = []
        for _ in range(40):
            t0 = time.perf_counter()
            _ = net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    p50 = float(statistics.median(samples))
    p95 = float(samples[int(round(0.95 * (len(samples) - 1)))])
    params = sum(p.numel() for p in det.model.parameters())
    return {
        "params": int(params),
        "weights_mb": round(Path(model_path).stat().st_size / (1024.0 * 1024.0), 3),
        "fp16_p50_ms": round(p50, 3),
        "fp16_p95_ms": round(p95, 3),
        "fp16_fps_p50": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
    }


def _pack_val_metrics(val_obj) -> dict[str, Any]:
    per_cls: dict[str, float] = {}
    if hasattr(val_obj.box, "ap50") and hasattr(val_obj.box, "ap_class_index"):
        for ci, ap in zip(val_obj.box.ap_class_index.tolist(), val_obj.box.ap50.tolist()):
            if 0 <= int(ci) < len(NWPU_CLASSES):
                per_cls[NWPU_CLASSES[int(ci)]] = round(float(ap), 4)
    return {
        "map50": round(float(val_obj.box.map50), 4),
        "map50_95": round(float(val_obj.box.map), 4),
        "precision": round(float(val_obj.box.mp), 4),
        "recall": round(float(val_obj.box.mr), 4),
        "per_class_ap50": per_cls,
    }


def _box_iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _nms_class_aware(dets: list[dict[str, Any]], iou_thr: float = 0.5) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for d in sorted(dets, key=lambda x: x["conf"], reverse=True):
        if all((d["cls"] != k["cls"]) or (_box_iou_xyxy(d["xyxy"], k["xyxy"]) < iou_thr) for k in kept):
            kept.append(d)
    return kept


def _eval_tiling(model_path: str, val_recs: list[dict[str, Any]], *, conf: float = 0.25, overlap: float = 0.20) -> dict[str, Any]:
    from PIL import Image
    from ultralytics import YOLO

    det = YOLO(model_path)

    def _score(preds_list):
        tot_gt = tot_m = small_gt = small_m = tot_p = 0
        for rec, preds in zip(val_recs, preds_list):
            tot_p += len(preds)
            used: set[int] = set()
            for cls_id, x1, y1, x2, y2 in rec["boxes"]:
                is_s = (x2 - x1) * (y2 - y1) < 32.0 * 32.0
                tot_gt += 1
                if is_s:
                    small_gt += 1
                best_i, best_iou = -1, 0.0
                for pi, p in enumerate(preds):
                    if pi in used or p["cls"] != cls_id:
                        continue
                    iou = _box_iou_xyxy((x1, y1, x2, y2), p["xyxy"])
                    if iou >= 0.5 and iou > best_iou:
                        best_iou, best_i = iou, pi
                if best_i >= 0:
                    used.add(best_i)
                    tot_m += 1
                    if is_s:
                        small_m += 1
        return {
            "images": len(val_recs),
            "gt_boxes": tot_gt,
            "pred_boxes": tot_p,
            "matched_boxes": tot_m,
            "overall_recall": round(tot_m / max(1, tot_gt), 4),
            "overall_precision": round(tot_m / max(1, tot_p), 4),
            "small_gt_boxes": small_gt,
            "small_matched_boxes": small_m,
            "small_object_recall": round(small_m / max(1, small_gt), 4) if small_gt else 0.0,
        }

    ff_preds, ff_ms = [], []
    td_preds, td_ms = [], []
    for rec in val_recs:
        t0 = time.perf_counter()
        r = det.predict(str(rec["path"]), imgsz=640, conf=conf, verbose=False)[0]
        ff_ms.append((time.perf_counter() - t0) * 1000.0)
        cur = []
        if r.boxes is not None and len(r.boxes):
            for b, c, cl in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()):
                cur.append({"xyxy": tuple(b), "conf": float(c), "cls": int(cl)})
        ff_preds.append(cur)

        im = Image.open(rec["path"]).convert("RGB")
        W, H = im.size
        tw, th = int(round(W * (0.5 + overlap * 0.5))), int(round(H * (0.5 + overlap * 0.5)))
        crops, offs = [], []
        for y0 in (0, max(0, H - th)):
            for x0 in (0, max(0, W - tw)):
                crops.append(im.crop((x0, y0, min(W, x0 + tw), min(H, y0 + th))))
                offs.append((x0, y0))
        t0 = time.perf_counter()
        rs = det.predict(crops, imgsz=640, conf=conf, verbose=False)
        merged = []
        for rr, (ox, oy) in zip(rs, offs):
            if rr.boxes is not None and len(rr.boxes):
                for (bx1, by1, bx2, by2), c, cl in zip(rr.boxes.xyxy.cpu().tolist(), rr.boxes.conf.cpu().tolist(), rr.boxes.cls.cpu().tolist()):
                    merged.append({"xyxy": (bx1 + ox, by1 + oy, bx2 + ox, by2 + oy), "conf": float(c), "cls": int(cl)})
        merged = _nms_class_aware(merged, iou_thr=0.5)
        td_ms.append((time.perf_counter() - t0) * 1000.0)
        td_preds.append(merged)

    ff_m = _score(ff_preds)
    ff_m["p50_ms"] = round(float(statistics.median(ff_ms)), 2)
    td_m = _score(td_preds)
    td_m["p50_ms"] = round(float(statistics.median(td_ms)), 2)
    return {
        "full_frame_640": ff_m,
        "tiled_2x2_overlap20_640": td_m,
        "overall_recall_delta_pp": round((td_m["overall_recall"] - ff_m["overall_recall"]) * 100.0, 2),
        "small_object_recall_delta_pp": round((td_m["small_object_recall"] - ff_m["small_object_recall"]) * 100.0, 2),
    }


def main() -> None:
    _ensure_deps()
    import torch
    from ultralytics import RTDETR, YOLO

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    work_dir = Path("/kaggle/working/nwpu_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    yaml_path, ds_info, val_recs = _build_nwpu_yolo_dataset(work_dir, seed=42)

    epochs = 25
    batch = 16
    imgsz = 640
    results_models: dict[str, Any] = {}
    yolo11n_best = ""

    for name, weights, is_rtdetr, bs in (
        ("yolo11n", "yolo11n.pt", False, batch),
        ("yolo11m", "yolo11m.pt", False, batch),
        ("rtdetr_l", "rtdetr-l.pt", True, 8),
    ):
        print(f"[train] {name} ({weights}) ...", flush=True)
        t0 = time.perf_counter()
        det = RTDETR(weights) if is_rtdetr else YOLO(weights)
        det.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=bs,
            seed=42,
            workers=2,
            project=str(work_dir / "runs"),
            name=name,
            exist_ok=True,
            verbose=False,
        )
        train_s = round(time.perf_counter() - t0, 1)
        best_pt = str(work_dir / "runs" / name / "weights" / "best.pt")
        if name == "yolo11n":
            yolo11n_best = best_pt
        val_det = RTDETR(best_pt) if is_rtdetr else YOLO(best_pt)
        val_obj = val_det.val(data=str(yaml_path), imgsz=imgsz, batch=bs, verbose=False)
        prof = _profile_latency(best_pt, is_rtdetr=is_rtdetr, imgsz=imgsz)
        results_models[name] = {
            **_pack_val_metrics(val_obj),
            **prof,
            "train_seconds": train_s,
            "architecture": "Hybrid Transformer (NMS-free)" if is_rtdetr else "CNN + NMS",
        }
        print(f"[done] {name}: mAP50={results_models[name]['map50']} mAP50-95={results_models[name]['map50_95']} p50={prof['fp16_p50_ms']}ms", flush=True)

    print("[tiling] Evaluating YOLO11n full-frame vs 2x2 overlapping tiles on NWPU VHR-10 val ...", flush=True)
    tiling_res = _eval_tiling(yolo11n_best, val_recs)

    receipt = {
        "schema": "yolo_edge_bench.nwpu_vhr10_imint_t4.v1",
        "hardware": gpu_name,
        "dataset": "NWPU VHR-10 (10 geospatial overhead satellite classes)",
        "split": ds_info,
        "training_config": {"epochs": epochs, "imgsz": imgsz, "seed": 42},
        "models": results_models,
        "tiling_yolo11n": tiling_res,
        "limits": [
            "NWPU VHR-10 contains 650 annotated satellite images (horizontal bounding boxes, not oriented OBB); 80/20 SHA-256-disjoint split (seed=42).",
            "Trained for 25 epochs on Tesla T4; RT-DETR-L uses batch=8 to fit VRAM cleanly alongside YOLO11n/m at batch=16.",
            "Latency measured at batch=1 FP16 on Tesla T4 (warmup excluded); target-edge deployment requires Jetson/TensorRT INT8 profiling.",
        ],
    }
    out_path = Path("nwpu_vhr10_imint_t4.json")
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)
    for w in ("yolo11n.pt", "yolo11m.pt", "rtdetr-l.pt"):
        Path(w).unlink(missing_ok=True)
    print("[done] Saved", out_path.resolve(), flush=True)
    print("TILING:", json.dumps(tiling_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def emit_kaggle_kernel(
    out_dir: Path,
    *,
    slug: str = "nwpu-vhr10-satellite-imint-t4",
    dataset_source: str = "larbisck/nwpu-vhr-10",
) -> Path:
    kdir = out_dir / "kaggle_kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": f"lyftium/{slug}",
        "title": "nwpu-vhr10-satellite-imint-t4",
        "code_file": "bench_nwpu_vhr10_imint_t4.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [dataset_source],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (kdir / "bench_nwpu_vhr10_imint_t4.py").write_text(KERNEL_SCRIPT, encoding="utf-8")
    return kdir


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit Kaggle T4 NWPU VHR-10 satellite/IMINT kernel.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/nwpu_imint_t4_push"))
    args = parser.parse_args()
    kdir = emit_kaggle_kernel(args.out_dir)
    print(f"Emitted Kaggle kernel in {kdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
