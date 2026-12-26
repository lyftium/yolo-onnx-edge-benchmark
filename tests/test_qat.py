"""Lightweight pure-CPU unit tests for yolo_edge_bench.qat (zero torch/downloads)."""

from __future__ import annotations

import json

import pytest

from yolo_edge_bench.qat import (
    SCHEMA_QAT_RECEIPT,
    compute_subset_sha256,
    main,
    resolve_qat_mode_label,
    select_train_subset,
    should_attach_fake_quant,
    validate_onnx_output_shape,
)


def test_honest_qat_mode_label():
    assert resolve_qat_mode_label(True) == "qat_mixed_int8"
    assert resolve_qat_mode_label(False) == "ptq_mixed_int8_finetuned"


def test_select_train_subset_deterministic_and_excludes_forbidden():
    candidates = list(range(1, 201))
    forbidden = [10, 20, 30, 40]
    ids_a, hash_a = select_train_subset(candidates, subset_size=25, seed=42, forbidden_ids=forbidden)
    ids_b, hash_b = select_train_subset(candidates, subset_size=25, seed=42, forbidden_ids=forbidden)
    ids_c, hash_c = select_train_subset(candidates, subset_size=25, seed=7, forbidden_ids=forbidden)
    assert ids_a == ids_b
    assert hash_a == hash_b
    assert len(hash_a) == 64
    assert hash_a == compute_subset_sha256(ids_a)
    assert ids_a != ids_c
    assert hash_a != hash_c
    assert set(ids_a).isdisjoint(set(forbidden))

    with pytest.raises(ValueError, match="Not enough eligible"):
        select_train_subset([1, 2, 3], subset_size=5, seed=42)


def test_should_attach_fake_quant_excludes_detection_head():
    assert should_attach_fake_quant("model.0.conv") is True
    assert should_attach_fake_quant("model.22.cv2.conv") is True
    assert should_attach_fake_quant("model.23") is False
    assert should_attach_fake_quant("model.23.dfl.conv") is False
    assert should_attach_fake_quant("net.model.23.cv3.0.conv") is False


def test_validate_onnx_output_shape():
    validate_onnx_output_shape([1, 84, 2100])
    with pytest.raises(ValueError, match="Expected 3D"):
        validate_onnx_output_shape([84, 2100])
    with pytest.raises(ValueError, match="Unexpected ONNX output shape"):
        validate_onnx_output_shape([1, 85, 2100])


def test_qat_cli_dry_run_honest_labels(capsys: pytest.CaptureFixture[str]):
    assert main(["--dry-run", "--epochs", "2", "--seed", "42"]) == 0
    p1 = json.loads(capsys.readouterr().out)
    assert p1["dry_run"] is True
    assert p1["schema"] == SCHEMA_QAT_RECEIPT
    assert p1["planned_mode_label"] == "qat_mixed_int8"

    assert main(["--dry-run", "--no-fake-quant"]) == 0
    p2 = json.loads(capsys.readouterr().out)
    assert p2["planned_mode_label"] == "ptq_mixed_int8_finetuned"
