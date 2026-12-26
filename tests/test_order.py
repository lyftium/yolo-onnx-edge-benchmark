import copy
import runpy
from pathlib import Path

import numpy as np
import pytest

cpp = Path(__file__).resolve().parents[1] / "cpp"
compare = runpy.run_path(str(cpp / "compare_order.py"))["compare"]
load_bundle = runpy.run_path(str(cpp / "replay_gpu.py"))["load_bundle"]


def test_preflight(tmp_path):
    (tmp_path / "yolo11n.onnx").write_bytes(b"test")
    for ids, shape in [
        (np.zeros(64, dtype=int), (64, 3, 320, 320)),
        (np.arange(64), (64, 1, 2, 2)),
    ]:
        np.savez(
            tmp_path / "images.npz", ids=ids, images=np.zeros(shape, dtype=np.uint8)
        )
        with pytest.raises(ValueError):
            load_bundle(tmp_path)


@pytest.fixture
def pair():
    modes = ["fp32", "fp16_allowed"]
    run = dict(
        device="test",
        trt="test",
        torch="test",
        order=modes,
        model_sha256="abc",
        pixels_sha256="def",
        ids=list(range(64)),
        runs={m: [1.0] * 320 for m in modes},
        counts={m: [[1, 0, 0] for _ in range(64)] for m in modes},
    )
    reverse = copy.deepcopy(run)
    reverse["order"].reverse()
    return run, reverse


def test_pass_order(pair):
    a, b = pair
    b["counts"]["fp32"][3] = [0, 0, 1]
    b["runs"]["fp32"][:64] = [3.0] * 64
    result = compare(a, b)["fp32"]
    assert result["counts_changed_images"] == 1
    assert result["reverse"]["pass_medians_ms"] == [3, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "key",
    [
        "device",
        "board",
        "model_sha256",
        "pixels_sha256",
        "trt",
        "torch",
        "ids",
        "order",
    ],
)
def test_mismatched_pair(pair, key):
    a, b = pair
    b[key] = "changed"
    with pytest.raises(ValueError):
        compare(a, b)


def test_nonfinite(pair):
    a, b = pair
    a["runs"]["fp32"][0] = float("inf")
    with pytest.raises(ValueError):
        compare(a, b)
