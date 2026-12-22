"""Overlapping tiled inference & cross-tile NMS for Very-High-Resolution (VHR) imagery.

Addresses small-object detection on large rasters (satellite EO/SAR tiles, NDT
radiography, or large-format engineering sheets) where naive downscaling to 640x640
destroys small targets. Implements deterministic clamped sliding-window tiling,
global coordinate projection, and class-aware NMS + boundary containment merging.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from yolo_edge_bench.benchmark import box_iou, decode_yolo_detections


@dataclass(frozen=True)
class TileDetection:
    class_id: int
    conf: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class TileSpec:
    tile_id: int
    x1: int
    y1: int
    x2: int
    y2: int


def generate_tiles(
    img_h: int,
    img_w: int,
    tile_size: int = 640,
    overlap_ratio: float = 0.20,
) -> list[TileSpec]:
    """Generate a deterministic clamped tile grid covering 100% of an (H, W) raster."""
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if not (0.0 <= overlap_ratio < 0.9):
        raise ValueError("overlap_ratio must be in [0.0, 0.9)")

    stride = max(1, int(round(tile_size * (1.0 - overlap_ratio))))

    def _axis_starts(length: int) -> list[int]:
        if length <= tile_size:
            return [0]
        starts = list(range(0, length - tile_size, stride))
        last = length - tile_size
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    ys = _axis_starts(img_h)
    xs = _axis_starts(img_w)
    tiles: list[TileSpec] = []
    tid = 0
    for y1 in ys:
        y2 = min(img_h, y1 + tile_size)
        for x1 in xs:
            x2 = min(img_w, x1 + tile_size)
            tiles.append(TileSpec(tile_id=tid, x1=x1, y1=y1, x2=x2, y2=y2))
            tid += 1
    return tiles


def _containment_ratio(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_inner = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return float(inter / area_inner) if area_inner > 0.0 else 0.0


def merge_tile_detections(
    detections: list[TileDetection],
    *,
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.80,
) -> list[TileDetection]:
    """Class-aware cross-tile NMS + containment suppression for clipped boundary boxes."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: list[TileDetection] = []
    for cand in ordered:
        duplicate = False
        for prev in kept:
            if prev.class_id != cand.class_id:
                continue
            if box_iou(np.asarray(cand.box), np.asarray(prev.box)) >= iou_threshold:
                duplicate = True
                break
            if _containment_ratio(cand.box, prev.box) >= containment_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def build_vhr_small_object_scene(
    base_rgb: np.ndarray,
    canvas_size: int = 1920,
    patch_size: int = 384,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Embed 4 scaled-down real scenes into a VHR raster to benchmark small-object recall."""
    import cv2

    patch = cv2.resize(base_rgb, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(7)
    canvas = rng.integers(105, 135, size=(canvas_size, canvas_size, 3), dtype=np.uint8)
    placements = [
        (120, 120),
        (canvas_size - patch_size - 120, 140),
        (140, canvas_size - patch_size - 120),
        (canvas_size - patch_size - 140, canvas_size - patch_size - 140),
    ]
    regions: list[tuple[int, int, int, int]] = []
    for px, py in placements:
        canvas[py : py + patch_size, px : px + patch_size] = patch
        regions.append((px, py, px + patch_size, py + patch_size))
    return canvas, regions


def _letterbox_rgb(img_rgb: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    import cv2

    h, w = img_rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - nw) / 2.0
    pad_y = (size - nh) / 2.0
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    x0, y0 = int(round(pad_x)), int(round(pad_y))
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas, scale, float(x0), float(y0)


def _run_ort_on_crop(
    sess: Any,
    input_name: str,
    crop_rgb: np.ndarray,
    imgsz: int,
    conf_thres: float,
) -> list[TileDetection]:
    lb, scale, pad_x, pad_y = _letterbox_rgb(crop_rgb, imgsz)
    inp = np.transpose(lb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    raw = sess.run(None, {input_name: inp})[0]
    dets = decode_yolo_detections(raw, conf_thresh=conf_thres, iou_thresh=0.45)
    mapped: list[TileDetection] = []
    for d in dets:
        bx1, by1, bx2, by2 = d["xyxy"]
        x1 = (bx1 - pad_x) / scale
        y1 = (by1 - pad_y) / scale
        x2 = (bx2 - pad_x) / scale
        y2 = (by2 - pad_y) / scale
        mapped.append(TileDetection(class_id=int(d["class_id"]), conf=float(d["conf"]), box=(x1, y1, x2, y2)))
    return mapped


def run_tiling_benchmark(
    onnx_fp32_path: Path,
    *,
    onnx_int8_mixed_path: Path | None = None,
    canvas_size: int = 1920,
    patch_size: int = 384,
    tile_size: int = 640,
    overlap_ratio: float = 0.20,
    conf_thres: float = 0.25,
    threads: int = 4,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Compare full-frame 640 downscale vs. overlapping tiled ONNX FP32 & Mixed INT8 QDQ."""
    import cv2
    import onnxruntime as ort
    import ultralytics

    sample_img = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"
    bgr = cv2.imread(str(sample_img))
    if bgr is None:
        raise FileNotFoundError(f"Could not read sample image: {sample_img}")
    base_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    canvas, regions = build_vhr_small_object_scene(
        base_rgb, canvas_size=canvas_size, patch_size=patch_size
    )

    def _make_sess(path: Path) -> tuple[Any, str]:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        return sess, sess.get_inputs()[0].name

    fp32_sess, fp32_in = _make_sess(onnx_fp32_path)

    # Reference ground truth: detections on each embedded patch at native resolution
    ref_dets: list[TileDetection] = []
    for rx1, ry1, rx2, ry2 in regions:
        patch_dets = _run_ort_on_crop(
            fp32_sess, fp32_in, canvas[ry1:ry2, rx1:rx2], imgsz=tile_size, conf_thres=conf_thres
        )
        for d in patch_dets:
            ref_dets.append(
                TileDetection(
                    class_id=d.class_id,
                    conf=d.conf,
                    box=(d.box[0] + rx1, d.box[1] + ry1, d.box[2] + rx1, d.box[3] + ry1),
                )
            )

    def _score_against_ref(preds: list[TileDetection]) -> dict[str, Any]:
        matched = 0
        ious: list[float] = []
        used: set[int] = set()
        for ref in ref_dets:
            best_i = -1
            best_iou = 0.0
            for idx, pred in enumerate(preds):
                if idx in used or pred.class_id != ref.class_id:
                    continue
                v = box_iou(np.asarray(ref.box), np.asarray(pred.box))
                if v > best_iou:
                    best_iou = v
                    best_i = idx
            if best_i >= 0 and best_iou >= 0.50:
                used.add(best_i)
                matched += 1
                ious.append(best_iou)
        return {
            "ref_objects": len(ref_dets),
            "predicted_objects": len(preds),
            "matched_objects": matched,
            "small_object_recall": round(matched / max(1, len(ref_dets)), 4),
            "mean_matched_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        }

    # 1. Full-frame downscale (1920 -> 640)
    _run_ort_on_crop(fp32_sess, fp32_in, canvas, imgsz=tile_size, conf_thres=conf_thres)
    t0 = time.perf_counter()
    full_dets = _run_ort_on_crop(fp32_sess, fp32_in, canvas, imgsz=tile_size, conf_thres=conf_thres)
    full_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Overlapping tiled inference
    tiles = generate_tiles(canvas_size, canvas_size, tile_size=tile_size, overlap_ratio=overlap_ratio)

    def _run_tiled(sess: Any, in_name: str) -> tuple[list[TileDetection], float]:
        # Warmup 1 tile
        t_first = tiles[0]
        _run_ort_on_crop(
            sess,
            in_name,
            canvas[t_first.y1 : t_first.y2, t_first.x1 : t_first.x2],
            imgsz=tile_size,
            conf_thres=conf_thres,
        )
        t_start = time.perf_counter()
        raw_global: list[TileDetection] = []
        for t in tiles:
            crop = canvas[t.y1 : t.y2, t.x1 : t.x2]
            tdets = _run_ort_on_crop(sess, in_name, crop, imgsz=tile_size, conf_thres=conf_thres)
            for d in tdets:
                raw_global.append(
                    TileDetection(
                        class_id=d.class_id,
                        conf=d.conf,
                        box=(d.box[0] + t.x1, d.box[1] + t.y1, d.box[2] + t.x1, d.box[3] + t.y1),
                    )
                )
        merged = merge_tile_detections(raw_global, iou_threshold=0.45, containment_threshold=0.80)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return merged, elapsed_ms

    tiled_fp32_dets, tiled_fp32_ms = _run_tiled(fp32_sess, fp32_in)

    modes: list[dict[str, Any]] = [
        {
            "mode": "full_frame_downscale_fp32",
            "tiles_evaluated": 1,
            "latency_ms": round(full_ms, 2),
            **_score_against_ref(full_dets),
        },
        {
            "mode": "tiled_overlap20_fp32",
            "tiles_evaluated": len(tiles),
            "latency_ms": round(tiled_fp32_ms, 2),
            **_score_against_ref(tiled_fp32_dets),
        },
    ]

    if onnx_int8_mixed_path is not None and onnx_int8_mixed_path.is_file():
        qdq_sess, qdq_in = _make_sess(onnx_int8_mixed_path)
        tiled_qdq_dets, tiled_qdq_ms = _run_tiled(qdq_sess, qdq_in)
        modes.append(
            {
                "mode": "tiled_overlap20_int8_qdq_fp32_head",
                "tiles_evaluated": len(tiles),
                "latency_ms": round(tiled_qdq_ms, 2),
                **_score_against_ref(tiled_qdq_dets),
            }
        )

    receipt: dict[str, Any] = {
        "schema": "lyftium.vhr_tiling_benchmark.v1",
        "raster": {
            "canvas_size": canvas_size,
            "embedded_patch_size": patch_size,
            "tile_size": tile_size,
            "overlap_ratio": overlap_ratio,
            "tile_count": len(tiles),
        },
        "modes": modes,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-fp32", type=Path, required=True)
    parser.add_argument("--onnx-int8-mixed", type=Path, default=None)
    parser.add_argument("--canvas-size", type=int, default=1920)
    parser.add_argument("--patch-size", type=int, default=384)
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/tiling_benchmark.json"))
    args = parser.parse_args(argv)

    receipt = run_tiling_benchmark(
        args.onnx_fp32,
        onnx_int8_mixed_path=args.onnx_int8_mixed,
        canvas_size=args.canvas_size,
        patch_size=args.patch_size,
        tile_size=args.tile_size,
        overlap_ratio=args.overlap,
        threads=args.threads,
        out_path=args.out,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
