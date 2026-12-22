from __future__ import annotations

import json
from pathlib import Path

from yolo_edge_bench.tiling import TileDetection, generate_tiles, merge_tile_detections


def test_generate_tiles_covers_full_raster_with_clamped_edges() -> None:
    tiles = generate_tiles(1920, 1920, tile_size=640, overlap_ratio=0.20)
    assert len(tiles) == 16  # 4 x 4 grid for 1920 with stride 512
    assert tiles[0].x1 == 0 and tiles[0].y1 == 0
    assert tiles[-1].x2 == 1920 and tiles[-1].y2 == 1920
    for t in tiles:
        assert (t.x2 - t.x1) == 640
        assert (t.y2 - t.y1) == 640


def test_merge_tile_detections_deduplicates_overlap_and_clipped_fragments() -> None:
    dets = [
        # Full detection on Tile A
        TileDetection(class_id=0, conf=0.92, box=(500.0, 500.0, 560.0, 560.0)),
        # Duplicate overlapping detection on Tile B
        TileDetection(class_id=0, conf=0.81, box=(504.0, 498.0, 562.0, 558.0)),
        # Clipped boundary fragment fully contained inside full box
        TileDetection(class_id=0, conf=0.65, box=(502.0, 502.0, 520.0, 555.0)),
        # Distinct class at same location must be preserved
        TileDetection(class_id=1, conf=0.88, box=(500.0, 500.0, 560.0, 560.0)),
    ]
    merged = merge_tile_detections(dets, iou_threshold=0.45, containment_threshold=0.80)
    assert len(merged) == 2
    assert {d.class_id for d in merged} == {0, 1}


def test_committed_tiling_receipt_schema() -> None:
    receipt_path = Path("results/tiling_benchmark.json")
    if not receipt_path.is_file():
        return
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["schema"] == "lyftium.vhr_tiling_benchmark.v1"
    by_mode = {m["mode"]: m for m in data["modes"]}
    assert "full_frame_downscale_fp32" in by_mode
    assert "tiled_overlap20_fp32" in by_mode
    assert (
        by_mode["tiled_overlap20_fp32"]["small_object_recall"]
        > by_mode["full_frame_downscale_fp32"]["small_object_recall"]
    )
