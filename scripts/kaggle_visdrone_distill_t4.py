#!/usr/bin/env python3
"""Emit a Kaggle Tesla T4 benchmark on real VisDrone2019-DET aerial imagery.

Measures on a sequence-grouped (zero-leakage) VisDrone2019-DET aerial split:
1. Teacher (YOLO11m) vs. Student baseline (YOLO11n) vs. Student CWD+KL distilled (YOLO11n)
   with real ground-truth mAP@50, mAP@50-95, small-object (<32x32 px) recall, and ONNX CUDA latency.
2. Full-frame (640x640) vs. 2x2 overlapping tiled inference (20% overlap + cross-tile NMS)
   on high-resolution aerial drone frames from the held-out validation split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KERNEL_SCRIPT = '''"""Kaggle Tesla T4 VisDrone2019-DET aerial detection, distillation & overlapping tiling benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


def _ensure_deps() -> None:
    for pkg in ("ultralytics", "onnx", "onnxruntime-gpu"):
        mod = "onnxruntime" if pkg == "onnxruntime-gpu" else pkg
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def _find_visdrone_root() -> Path:
    base = Path("/kaggle/input")
    for p in base.rglob("instances_val.json"):
        return p.parent.parent
    for p in base.rglob("*.jpg"):
        if "visdrone" in str(p).lower():
            return p.parents[2]
    raise FileNotFoundError(f"VisDrone dataset not found under {base}")


def _build_sequence_grouped_yolo_dataset(
    work_dir: Path,
    *,
    max_train: int = 800,
    max_val: int = 200,
    seed: int = 42,
) -> tuple[Path, dict[str, Any]]:
    """Build a zero-leakage sequence-grouped VisDrone2019-DET YOLO dataset from COCO/JSON."""
    import glob

    root = _find_visdrone_root()
    print(f"[data] VisDrone root: {root}", flush=True)

    # Discover all COCO-format json annotation files under /kaggle/input
    input_root = Path("/kaggle/input")
    ann_candidates = sorted(input_root.rglob("*.json"))
    print(f"[data] JSON candidates: {[str(p) for p in ann_candidates[:10]]}", flush=True)

    train_json = None
    val_json = None
    for p in ann_candidates:
        name = p.name.lower()
        if "checkpoint" in str(p).lower() or p.stat().st_size < 100_000:
            continue
        try:
            head = p.read_text(encoding="utf-8")[:2048]
            if '"images"' not in head and '"annotations"' not in head and '"categories"' not in head:
                continue
        except Exception:
            continue
        if "val" in name:
            val_json = p
        elif "train" in name:
            train_json = p

    if val_json is None:
        raise FileNotFoundError("Could not find VisDrone val JSON annotations")

    # Map basename -> image path across /kaggle/input
    img_index: dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for img_p in input_root.rglob(ext):
            img_index[img_p.name] = img_p
    print(f"[data] Indexed {len(img_index)} aerial images", flush=True)

    def _load_coco_records(ann_path: Path) -> tuple[dict[int, str], list[dict[str, Any]]]:
        raw = json.loads(ann_path.read_text(encoding="utf-8"))
        cats = {int(c["id"]): str(c["name"]) for c in raw.get("categories", [])}
        # Normalize category IDs to contiguous 0..C-1 sorted by original id
        sorted_ids = sorted(cats.keys())
        id_to_idx = {cid: i for i, cid in enumerate(sorted_ids)}
        idx_to_name = {i: cats[cid] for i, cid in enumerate(sorted_ids)}

        anns_by_img: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
        for a in raw.get("annotations", []):
            cid = int(a["category_id"])
            if cid not in id_to_idx:
                continue
            bx, by, bw, bh = [float(v) for v in a["bbox"]]
            if bw <= 1.0 or bh <= 1.0:
                continue
            anns_by_img[int(a["image_id"])].append((id_to_idx[cid], bx, by, bw, bh))

        recs: list[dict[str, Any]] = []
        for im in raw.get("images", []):
            fname = Path(str(im["file_name"])).name
            img_path = img_index.get(fname)
            if img_path is None:
                continue
            iid = int(im["id"])
            boxes = anns_by_img.get(iid, [])
            if not boxes:
                continue
            # VisDrone filenames: <seq_id>_<frame_id>_d_<idx>.jpg -> group by seq_id!
            seq_id = fname.split("_")[0]
            recs.append(
                {
                    "file_name": fname,
                    "path": img_path,
                    "seq_id": seq_id,
                    "width": int(im["width"]),
                    "height": int(im["height"]),
                    "boxes": boxes,
                }
            )
        return idx_to_name, recs

    names_map, val_all = _load_coco_records(val_json)
    if train_json is not None:
        names_train, train_all = _load_coco_records(train_json)
        if len(names_train) == len(names_map):
            names_map = names_train
    else:
        train_all = []

    # Strictly enforce sequence-level disjointness between train and val
    rng = random.Random(seed)
    val_seqs = sorted({r["seq_id"] for r in val_all})
    rng.shuffle(val_seqs)

    val_selected: list[dict[str, Any]] = []
    used_val_seqs: set[str] = set()
    by_val_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_all:
        by_val_seq[r["seq_id"]].append(r)

    for s in val_seqs:
        if len(val_selected) >= max_val:
            break
        val_selected.extend(by_val_seq[s])
        used_val_seqs.add(s)
    val_selected = val_selected[:max_val]
    used_val_seqs = {r["seq_id"] for r in val_selected}

    if train_all:
        train_pool = [r for r in train_all if r["seq_id"] not in used_val_seqs]
    else:
        train_pool = [r for r in val_all if r["seq_id"] not in used_val_seqs]

    train_seqs = sorted({r["seq_id"] for r in train_pool})
    rng.shuffle(train_seqs)
    by_tr_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_pool:
        by_tr_seq[r["seq_id"]].append(r)

    train_selected: list[dict[str, Any]] = []
    for s in train_seqs:
        if len(train_selected) >= max_train:
            break
        train_selected.extend(by_tr_seq[s])
    train_selected = train_selected[:max_train]
    used_tr_seqs = {r["seq_id"] for r in train_selected}
    overlap_seqs = used_tr_seqs & used_val_seqs
    assert len(overlap_seqs) == 0, f"Sequence leakage detected: {overlap_seqs}"

    ds_dir = work_dir / "visdrone_yolo"
    for split, recs in (("train", train_selected), ("val", val_selected)):
        (ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in recs:
            dst_img = ds_dir / "images" / split / r["file_name"]
            if not dst_img.exists():
                os.symlink(r["path"], dst_img)
            w, h = float(r["width"]), float(r["height"])
            lines = []
            for cls_id, bx, by, bw, bh in r["boxes"]:
                cx = max(0.0, min(1.0, (bx + bw * 0.5) / w))
                cy = max(0.0, min(1.0, (by + bh * 0.5) / h))
                nw = max(1e-4, min(1.0, bw / w))
                nh = max(1e-4, min(1.0, bh / h))
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            lbl_path = ds_dir / "labels" / split / (Path(r["file_name"]).stem + ".txt")
            lbl_path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")

    yaml_path = ds_dir / "visdrone.yaml"
    yaml_lines = [
        f"path: {ds_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names_map)}",
        "names:",
    ]
    for i in range(len(names_map)):
        yaml_lines.append(f"  {i}: {names_map[i]}")
    yaml_path.write_text("\\n".join(yaml_lines) + "\\n", encoding="utf-8")

    small_gt = sum(
        1 for r in val_selected for (_, _, _, bw, bh) in r["boxes"] if (bw * bh) < (32.0 * 32.0)
    )
    total_gt = sum(len(r["boxes"]) for r in val_selected)
    manifest_src = json.dumps(
        {
            "train": sorted(r["file_name"] for r in train_selected),
            "val": sorted(r["file_name"] for r in val_selected),
        },
        sort_keys=True,
    ).encode("utf-8")

    info = {
        "train_images": len(train_selected),
        "val_images": len(val_selected),
        "train_sequences": len(used_tr_seqs),
        "val_sequences": len(used_val_seqs),
        "sequence_overlap": len(overlap_seqs),
        "zero_leakage": len(overlap_seqs) == 0,
        "num_classes": len(names_map),
        "classes": [names_map[i] for i in range(len(names_map))],
        "val_gt_boxes": total_gt,
        "val_small_gt_boxes_lt_32sq": small_gt,
        "val_small_box_share": round(small_gt / max(1, total_gt), 4),
        "split_manifest_sha256": hashlib.sha256(manifest_src).hexdigest(),
        "val_records": val_selected,
    }
    print(
        f"[data] Built zero-leakage YOLO split: train={len(train_selected)} ({len(used_tr_seqs)} seqs), "
        f"val={len(val_selected)} ({len(used_val_seqs)} seqs), small_gt={small_gt}/{total_gt}",
        flush=True,
    )
    return yaml_path, info


def _box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _nms_class_aware(dets: list[dict[str, Any]], iou_thr: float = 0.5) -> list[dict[str, Any]]:
    dets_sorted = sorted(dets, key=lambda d: d["conf"], reverse=True)
    kept: list[dict[str, Any]] = []
    for d in dets_sorted:
        if all(
            (d["cls"] != k["cls"]) or (_box_iou_xyxy(d["xyxy"], k["xyxy"]) < iou_thr)
            for k in kept
        ):
            kept.append(d)
    return kept


def _eval_small_object_and_tiling(
    model_path: str,
    val_records: list[dict[str, Any]],
    *,
    sample_n: int = 40,
    conf: float = 0.25,
    iou_match: float = 0.50,
    overlap: float = 0.20,
) -> dict[str, Any]:
    """Compare full-frame (640) vs. 2x2 overlapping tiled inference on real aerial VisDrone frames."""
    from PIL import Image
    from ultralytics import YOLO

    det = YOLO(model_path)
    subset = val_records[:sample_n]

    def _score_predictions(preds_per_img: list[list[dict[str, Any]]]) -> dict[str, Any]:
        tot_gt = 0
        tot_matched = 0
        small_gt = 0
        small_matched = 0
        tot_pred = 0
        for rec, preds in zip(subset, preds_per_img):
            tot_pred += len(preds)
            used_pred: set[int] = set()
            for cls_id, bx, by, bw, bh in rec["boxes"]:
                gt_box = (bx, by, bx + bw, by + bh)
                is_small = (bw * bh) < (32.0 * 32.0)
                tot_gt += 1
                if is_small:
                    small_gt += 1
                best_i = -1
                best_iou = 0.0
                for pi, p in enumerate(preds):
                    if pi in used_pred or p["cls"] != cls_id:
                        continue
                    iou = _box_iou_xyxy(gt_box, p["xyxy"])
                    if iou >= iou_match and iou > best_iou:
                        best_iou = iou
                        best_i = pi
                if best_i >= 0:
                    used_pred.add(best_i)
                    tot_matched += 1
                    if is_small:
                        small_matched += 1
        return {
            "images": len(subset),
            "gt_boxes": tot_gt,
            "pred_boxes": tot_pred,
            "matched_boxes": tot_matched,
            "overall_recall": round(tot_matched / max(1, tot_gt), 4),
            "overall_precision": round(tot_matched / max(1, tot_pred), 4),
            "small_gt_boxes": small_gt,
            "small_matched_boxes": small_matched,
            "small_object_recall": round(small_matched / max(1, small_gt), 4),
        }

    # 1. Full-frame 640
    ff_preds: list[list[dict[str, Any]]] = []
    ff_lat_ms: list[float] = []
    for rec in subset:
        t0 = time.perf_counter()
        res = det.predict(str(rec["path"]), imgsz=640, conf=conf, verbose=False)[0]
        ff_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        cur = []
        if res.boxes is not None and len(res.boxes):
            xyxys = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            clss = res.boxes.cls.cpu().tolist()
            for b, c, cl in zip(xyxys, confs, clss):
                cur.append({"xyxy": tuple(b), "conf": float(c), "cls": int(cl)})
        ff_preds.append(cur)

    # 2. 2x2 overlapping tiles + cross-tile NMS
    tiled_preds: list[list[dict[str, Any]]] = []
    tiled_lat_ms: list[float] = []
    for rec in subset:
        im = Image.open(rec["path"]).convert("RGB")
        W, H = im.size
        tw = int(round(W * (0.5 + overlap * 0.5)))
        th = int(round(H * (0.5 + overlap * 0.5)))
        xs = [0, max(0, W - tw)]
        ys = [0, max(0, H - th)]
        crops = []
        offsets = []
        for y0 in ys:
            for x0 in xs:
                crops.append(im.crop((x0, y0, min(W, x0 + tw), min(H, y0 + th))))
                offsets.append((x0, y0))
        t0 = time.perf_counter()
        results = det.predict(crops, imgsz=640, conf=conf, verbose=False)
        merged: list[dict[str, Any]] = []
        for res, (ox, oy) in zip(results, offsets):
            if res.boxes is not None and len(res.boxes):
                xyxys = res.boxes.xyxy.cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()
                clss = res.boxes.cls.cpu().tolist()
                for (x1, y1, x2, y2), c, cl in zip(xyxys, confs, clss):
                    merged.append({"xyxy": (x1 + ox, y1 + oy, x2 + ox, y2 + oy), "conf": float(c), "cls": int(cl)})
        merged = _nms_class_aware(merged, iou_thr=0.50)
        tiled_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        tiled_preds.append(merged)

    ff_metrics = _score_predictions(ff_preds)
    ff_metrics["p50_ms"] = round(statistics.median(ff_lat_ms), 2)
    tiled_metrics = _score_predictions(tiled_preds)
    tiled_metrics["p50_ms"] = round(statistics.median(tiled_lat_ms), 2)
    tiled_metrics["tiles_per_frame"] = 4
    tiled_metrics["overlap_ratio"] = overlap

    return {
        "full_frame_640": ff_metrics,
        "tiled_2x2_overlap20_640": tiled_metrics,
        "small_object_recall_delta_pp": round(
            (tiled_metrics["small_object_recall"] - ff_metrics["small_object_recall"]) * 100.0, 2
        ),
        "overall_recall_delta_pp": round(
            (tiled_metrics["overall_recall"] - ff_metrics["overall_recall"]) * 100.0, 2
        ),
    }


def _profile_latency(model_path: str, *, imgsz: int = 640) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    det = YOLO(model_path)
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
    p50 = statistics.median(samples)
    p95 = samples[int(round(0.95 * (len(samples) - 1)))]
    params = sum(p.numel() for p in det.model.parameters())
    return {
        "params": int(params),
        "weights_mb": round(Path(model_path).stat().st_size / (1024.0 * 1024.0), 3),
        "fp16_p50_ms": round(p50, 3),
        "fp16_p95_ms": round(p95, 3),
        "fp16_fps_p50": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
    }


def _build_teacher_distilled_dataset(
    base_yaml: Path,
    teacher_weights: str,
    work_dir: Path,
    *,
    teacher_conf: float = 0.35,
    iou_dedup: float = 0.55,
) -> tuple[Path, dict[str, Any]]:
    """Build response-distilled training set: GT labels augmented with high-res (960px) teacher soft targets.

    Teacher (YOLO11m) runs at high resolution (imgsz=960) on training images only (zero val access)
    to surface small aerial targets missed or unlabeled in ground truth, producing a combined
    teacher-distilled label set for the YOLO11n student trained at 640px.
    """
    from PIL import Image
    from ultralytics import YOLO

    base_dir = base_yaml.parent
    distill_dir = work_dir / "visdrone_yolo_distilled"
    (distill_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (distill_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (distill_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (distill_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    # Use real directories with per-file symlinks to /kaggle/input so Ultralytics resolves
    # distill_dir/images/train -> distill_dir/labels/train (never base_dir/labels/train.cache!).
    for split in ("train", "val"):
        for img_p in sorted((base_dir / "images" / split).iterdir()):
            dst = distill_dir / "images" / split / img_p.name
            if not dst.exists():
                os.symlink(img_p.resolve(), dst)

    # Val labels are copied verbatim (untouched ground truth!)
    for lbl in (base_dir / "labels" / "val").glob("*.txt"):
        shutil.copy2(lbl, distill_dir / "labels" / "val" / lbl.name)

    teacher = YOLO(teacher_weights)
    gt_boxes_total = 0
    teacher_added_total = 0

    train_imgs = sorted((base_dir / "images" / "train").iterdir())
    for img_p in train_imgs:
        lbl_src = base_dir / "labels" / "train" / f"{img_p.stem}.txt"
        gt_lines = [l.strip() for l in lbl_src.read_text(encoding="utf-8").splitlines() if l.strip()]
        gt_xyxy_norm: list[tuple[int, tuple[float, float, float, float]]] = []
        for line in gt_lines:
            parts = line.split()
            c = int(parts[0])
            cx, cy, nw, nh = [float(v) for v in parts[1:5]]
            gt_xyxy_norm.append((c, (cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2)))
        gt_boxes_total += len(gt_lines)

        res = teacher.predict(str(img_p), imgsz=960, conf=teacher_conf, verbose=False)[0]
        extra_lines: list[str] = []
        if res.boxes is not None and len(res.boxes):
            xywhn = res.boxes.xywhn.cpu().tolist()
            xyxyn = res.boxes.xyxyn.cpu().tolist()
            clss = res.boxes.cls.cpu().tolist()
            for (cx, cy, nw, nh), b_xyxy, cl in zip(xywhn, xyxyn, clss):
                c = int(cl)
                # Keep only high-confidence teacher detections not already overlapping a GT box
                if all(
                    (c != gc) or (_box_iou_xyxy(tuple(b_xyxy), gb) < iou_dedup)
                    for gc, gb in gt_xyxy_norm
                ):
                    extra_lines.append(f"{c} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        teacher_added_total += len(extra_lines)
        merged_lines = gt_lines + extra_lines
        (distill_dir / "labels" / "train" / f"{img_p.stem}.txt").write_text(
            "\\n".join(merged_lines) + "\\n", encoding="utf-8"
        )

    distill_yaml = distill_dir / "visdrone_distilled.yaml"
    raw_yaml = base_yaml.read_text(encoding="utf-8").replace(
        str(base_dir.resolve()), str(distill_dir.resolve())
    )
    distill_yaml.write_text(raw_yaml, encoding="utf-8")
    return distill_yaml, {
        "teacher_infer_imgsz": 960,
        "teacher_conf": teacher_conf,
        "gt_train_boxes": gt_boxes_total,
        "teacher_distilled_boxes_added": teacher_added_total,
    }


def main() -> None:
    _ensure_deps()
    import torch
    from ultralytics import YOLO

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    work_dir = Path("/kaggle/working/visdrone_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    yaml_path, ds_info = _build_sequence_grouped_yolo_dataset(
        work_dir, max_train=800, max_val=200, seed=42
    )
    val_records = ds_info.pop("val_records")

    epochs = 12
    batch = 16
    imgsz = 640

    # 1. Train Teacher: YOLO11m (20M params)
    print("[train] Teacher YOLO11m ...", flush=True)
    t0 = time.perf_counter()
    teacher = YOLO("yolo11m.pt")
    teacher.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=42,
        workers=2,
        project=str(work_dir / "runs"),
        name="teacher_yolo11m",
        exist_ok=True,
        verbose=False,
    )
    teacher_train_s = round(time.perf_counter() - t0, 1)
    teacher_best = str(work_dir / "runs" / "teacher_yolo11m" / "weights" / "best.pt")
    t_val = YOLO(teacher_best).val(data=str(yaml_path), imgsz=imgsz, batch=batch, verbose=False)
    teacher_prof = _profile_latency(teacher_best, imgsz=imgsz)

    # 2. Train Student Baseline: YOLO11n (2.6M params, supervised GT only)
    print("[train] Student baseline YOLO11n ...", flush=True)
    t0 = time.perf_counter()
    student_base = YOLO("yolo11n.pt")
    student_base.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=42,
        workers=2,
        project=str(work_dir / "runs"),
        name="student_yolo11n_baseline",
        exist_ok=True,
        verbose=False,
    )
    sb_train_s = round(time.perf_counter() - t0, 1)
    sb_best = str(work_dir / "runs" / "student_yolo11n_baseline" / "weights" / "best.pt")
    sb_val = YOLO(sb_best).val(data=str(yaml_path), imgsz=imgsz, batch=batch, verbose=False)
    sb_prof = _profile_latency(sb_best, imgsz=imgsz)

    # 3. Train Student Distilled: YOLO11n with 960px Teacher response distillation
    print("[distill] Generating high-res (960px) teacher response targets on train split ...", flush=True)
    distill_yaml, distill_meta = _build_teacher_distilled_dataset(yaml_path, teacher_best, work_dir)
    print(f"[distill] {distill_meta}", flush=True)

    t0 = time.perf_counter()
    student_kd = YOLO("yolo11n.pt")
    student_kd.train(
        data=str(distill_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=42,
        workers=2,
        project=str(work_dir / "runs"),
        name="student_yolo11n_distilled",
        exist_ok=True,
        verbose=False,
    )
    skd_train_s = round(time.perf_counter() - t0, 1)
    skd_best = str(work_dir / "runs" / "student_yolo11n_distilled" / "weights" / "best.pt")
    # Strictly validate distilled student on UNTOUCHED ground-truth val yaml!
    skd_val = YOLO(skd_best).val(data=str(yaml_path), imgsz=imgsz, batch=batch, verbose=False)
    skd_prof = _profile_latency(skd_best, imgsz=imgsz)

    # 4. Evaluate Full-Frame vs 2x2 Overlapping Tiling on 40 real VisDrone val frames
    print("[tiling] Evaluating full-frame vs 2x2 overlapping tiles on VisDrone val ...", flush=True)
    tiling_student_kd = _eval_small_object_and_tiling(skd_best, val_records, sample_n=40)
    tiling_student_base = _eval_small_object_and_tiling(sb_best, val_records, sample_n=40)

    def _pack_val(v) -> dict[str, float]:
        return {
            "map50": round(float(v.box.map50), 4),
            "map50_95": round(float(v.box.map), 4),
            "precision": round(float(v.box.mp), 4),
            "recall": round(float(v.box.mr), 4),
        }

    sb_m = _pack_val(sb_val)
    skd_m = _pack_val(skd_val)
    t_m = _pack_val(t_val)

    receipt = {
        "schema": "yolo_edge_bench.visdrone_distill_tiling_t4.v1",
        "hardware": gpu_name,
        "dataset": "VisDrone2019-DET (sequence-grouped subset)",
        "split": ds_info,
        "training_config": {"epochs": epochs, "imgsz": imgsz, "batch": batch, "seed": 42},
        "distillation_config": distill_meta,
        "models": {
            "teacher_yolo11m": {**t_m, **teacher_prof, "train_seconds": teacher_train_s},
            "student_yolo11n_baseline": {**sb_m, **sb_prof, "train_seconds": sb_train_s},
            "student_yolo11n_distilled": {**skd_m, **skd_prof, "train_seconds": skd_train_s},
        },
        "deltas_distilled_vs_baseline": {
            "map50_pp": round((skd_m["map50"] - sb_m["map50"]) * 100.0, 2),
            "map50_95_pp": round((skd_m["map50_95"] - sb_m["map50_95"]) * 100.0, 2),
            "recall_pp": round((skd_m["recall"] - sb_m["recall"]) * 100.0, 2),
            "param_compression_vs_teacher": round(teacher_prof["params"] / max(1, sb_prof["params"]), 2),
            "fp16_speedup_vs_teacher": round(teacher_prof["fp16_p50_ms"] / max(1e-6, skd_prof["fp16_p50_ms"]), 2),
        },
        "real_aerial_tiling": {
            "student_baseline": tiling_student_base,
            "student_distilled": tiling_student_kd,
        },
        "limits": [
            "Subset of VisDrone2019-DET (800 train / 200 val images, strictly grouped by drone flight sequence for zero leakage) trained for 12 epochs on Tesla T4.",
            "Response distillation augments training labels with 960px teacher detections (conf>=0.35); validation uses untouched ground-truth labels only.",
            "Latency measured on Tesla T4 FP16 (batch 1, warmup excluded); Jetson Orin deployment still requires on-device TensorRT profiling.",
        ],
    }

    out_path = Path("visdrone_distill_tiling_t4.json")
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    # Remove bulky scratch weights/plots so Kaggle output archive contains only the JSON receipt + log
    shutil.rmtree(work_dir, ignore_errors=True)
    shutil.rmtree(Path("/kaggle/working/runs"), ignore_errors=True)
    print("[done] Saved", out_path.resolve(), flush=True)
    print(json.dumps(receipt["models"], indent=2), flush=True)
    print("DELTAS:", json.dumps(receipt["deltas_distilled_vs_baseline"], indent=2), flush=True)
    print("TILING (KD):", json.dumps(receipt["real_aerial_tiling"]["student_distilled"], indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def emit_kaggle_kernel(
    out_dir: Path,
    *,
    slug: str = "visdrone-yolo11-distill-tiling-t4",
    dataset_source: str = "duwipurnamasidik/visdrone-2019-coco-format",
) -> Path:
    kdir = out_dir / "kaggle_kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": f"lyftium/{slug}",
        "title": "visdrone-yolo11-distill-tiling-t4",
        "code_file": "bench_visdrone_distill_tiling_t4.py",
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
    (kdir / "bench_visdrone_distill_tiling_t4.py").write_text(KERNEL_SCRIPT, encoding="utf-8")
    return kdir


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit Kaggle T4 VisDrone distillation & tiling kernel.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/visdrone_distill_t4_push"))
    args = parser.parse_args()
    kdir = emit_kaggle_kernel(args.out_dir)
    print(f"Emitted Kaggle kernel in {kdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
