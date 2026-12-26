"""Lightweight pure-CPU unit tests for yolo_edge_bench.precision_modes (no downloads/weights)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yolo_edge_bench.precision_modes import (
    SCHEMA_RECORDS,
    TimingProtocol,
    convert_paired_records,
    find_head_exclusion_nodes,
    main,
    merge_mode_records,
    validate_split_disjointness,
)


def _make_tiny_paired(n_cal: int = 4, n_eval: int = 6) -> dict:
    cal_ids = list(range(1, n_cal + 1))
    records = []
    for idx in range(n_eval):
        img_id = 100 + idx
        objs = 5
        records.append(
            {
                "image_id": img_id,
                "objects": objs,
                "fp32": {"counts": [4, 1, 1], "ms": 20.0 + idx},
                "full_int8": {"counts": [2, 0, 3], "ms": 10.0 + idx},
                "mixed_int8": {"counts": [3, 1, 2], "ms": 14.0 + idx},
            }
        )
    return {
        "shard_sha256": "a" * 64,
        "weights_sha256": "b" * 64,
        "calibration_ids": cal_ids,
        "head_exclusions": 108,
        "records": records,
    }


def test_validate_split_disjointness_rejects_overlaps():
    validate_split_disjointness([1, 2], [3, 4], train_ids=[5, 6])
    with pytest.raises(ValueError, match="Duplicate image IDs inside calibration"):
        validate_split_disjointness([1, 1], [3, 4])
    with pytest.raises(ValueError, match="Calibration/evaluation overlap"):
        validate_split_disjointness([1, 2], [2, 3])
    with pytest.raises(ValueError, match="Train/calibration overlap"):
        validate_split_disjointness([1, 2], [3, 4], train_ids=[2, 9])
    with pytest.raises(ValueError, match="Train/evaluation overlap"):
        validate_split_disjointness([1, 2], [3, 4], train_ids=[4, 9])


def test_convert_and_merge_mode_records():
    base = convert_paired_records(_make_tiny_paired())
    assert base["schema"] == SCHEMA_RECORDS
    assert set(base["modes"].keys()) == {"fp32", "ptq_full_int8", "ptq_mixed_int8"}
    assert base["modes"]["ptq_mixed_int8"]["head_exclusions"] == 108
    assert base["modes"]["fp32"]["model_bytes"] is None

    addition = {
        "schema": SCHEMA_RECORDS,
        "shard_sha256": "a" * 64,
        "weights_sha256": "b" * 64,
        "calibration_ids": base["calibration_ids"],
        "modes": {
            "qat_mixed_int8": {
                "hardware_label": "Linux x86_64 CPU, 2 intra-op threads",
                "model_bytes": 3100000,
                "source_records": "results/precision_modes_records.json",
            }
        },
        "records": [
            {
                "image_id": r["image_id"],
                "objects": r["objects"],
                "qat_mixed_int8": {"counts": [4, 0, 1], "ms": 13.5},
            }
            for r in base["records"]
        ],
    }
    merged = merge_mode_records(base, addition)
    assert "qat_mixed_int8" in merged["modes"]
    assert merged["records"][0]["qat_mixed_int8"]["counts"] == [4, 0, 1]

    with pytest.raises(ValueError, match="already exists"):
        merge_mode_records(merged, addition, allow_overwrite=False)


def test_find_head_exclusion_nodes():
    nodes = ["/model.0/conv/Conv", "/model.23/dfl/Conv", "/model.23/cv2.0/Conv"]
    assert find_head_exclusion_nodes(nodes) == ["/model.23/dfl/Conv", "/model.23/cv2.0/Conv"]
    with pytest.raises(ValueError, match="No detection head nodes"):
        find_head_exclusion_nodes(["/model.0/conv/Conv"])


def test_timing_protocol_defaults_match_paired_coco_spec():
    proto = TimingProtocol()
    assert proto.provider == "CPUExecutionProvider"
    assert proto.intra_op_threads == 2
    assert proto.inter_op_threads == 1
    assert proto.allow_spinning is False
    assert proto.warmups == 5
    assert proto.rotate_order_by_image is True
    assert proto.imgsz == 320


def test_cli_dry_run_prints_valid_json(capsys: pytest.CaptureFixture[str]):
    rc = main(["--dry-run", "--modes", "fp32", "qat_mixed_int8", "--mode-onnx", "qat_mixed_int8=/var/tmp/qat.onnx"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["dataset"]["calibration_images"] == 32
    assert payload["dataset"]["evaluation_images"] == 512
    assert payload["explicit_onnx"]["qat_mixed_int8"] == "/var/tmp/qat.onnx"
