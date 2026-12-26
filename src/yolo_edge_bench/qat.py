"""Quantization-Aware Training (QAT) / quantization-simulated fine-tuning pipeline.

Implements the P1-4 QAT recipe with strict data separation and honest mode labeling:

- qat_mixed_int8 is emitted ONLY when fake-quantization observers were active
  during training on modules outside the detection head (model.23).
- If fine-tuning runs without active fake-quantization observers, the exported
  row MUST be labeled ptq_mixed_int8_finetuned.
- Training data MUST come strictly from the COCO train split, disjoint from the
  32 calibration images and 512 evaluation images in val.parquet.
- Exported ONNX graphs are verified to preserve the exact [1, 84, N] output
  contract before mixed static QDQ PTQ is applied.

Heavy ML dependencies (torch, ultralytics, onnx, onnxruntime, pyarrow) are
imported lazily inside training/export functions so lightweight unit tests and
--dry-run run with stdlib + NumPy only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .labelled import CALIBRATION, SHARD, SIZE, WEIGHTS, prepare, verify
from .precision_modes import (
    HEAD_EXCLUSION_MARKER,
    find_head_exclusion_nodes,
    quantize_onnx_static_qdq,
    validate_split_disjointness,
)

SCHEMA_QAT_RECEIPT = "lyftium.edge_qat_receipt.v1"
DEFAULT_SUBSET_SIZE = 5000
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 3
DEFAULT_LR = 1e-4


@dataclass(frozen=True)
class QATConfig:
    """Deterministic configuration for QAT / simulated-QAT fine-tuning."""

    weights_path: Path = Path("yolo11n.pt")
    train_data_yaml: Path = Path("coco_train_subset.yaml")
    val_parquet: Path = Path("val.parquet")
    out_dir: Path = Path("/var/tmp/p1-4-edge-quant/qat_out")
    epochs: int = DEFAULT_EPOCHS
    lr: float = DEFAULT_LR
    batch_size: int = 16
    subset_size: int = DEFAULT_SUBSET_SIZE
    seed: int = DEFAULT_SEED
    imgsz: int = SIZE
    device: str = "cpu"
    threads: int = 2
    use_fake_quant: bool = True
    head_exclusion_marker: str = HEAD_EXCLUSION_MARKER


def resolve_qat_mode_label(fake_quant_active: bool) -> str:
    """Return the honest precision_mode label for a fine-tuned mixed-INT8 export."""
    return "qat_mixed_int8" if fake_quant_active else "ptq_mixed_int8_finetuned"


def select_train_subset(
    candidate_ids: Sequence[int],
    *,
    subset_size: int = DEFAULT_SUBSET_SIZE,
    seed: int = DEFAULT_SEED,
    forbidden_ids: Sequence[int] = (),
) -> tuple[list[int], str]:
    """Deterministically sample a disjoint COCO train subset and compute its SHA-256."""
    if subset_size <= 0:
        raise ValueError("subset_size must be positive")
    forbidden = {int(x) for x in forbidden_ids}
    unique_sorted = sorted({int(x) for x in candidate_ids} - forbidden)
    if len(unique_sorted) < subset_size:
        raise ValueError(
            f"Not enough eligible train IDs ({len(unique_sorted)}) for subset_size={subset_size}"
        )
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(unique_sorted), size=subset_size, replace=False)
    selected = sorted(unique_sorted[int(i)] for i in idx)
    digest = compute_subset_sha256(selected)
    return selected, digest


def compute_subset_sha256(image_ids: Sequence[int]) -> str:
    """Canonical SHA-256 digest of a sorted integer image-ID list."""
    canonical = ",".join(str(int(x)) for x in sorted(image_ids))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_onnx_output_shape(shape: Sequence[int | None]) -> None:
    """Ensure exported ONNX output keeps YOLO11 [1, 84, N] contract."""
    if len(shape) != 3:
        raise ValueError(f"Expected 3D ONNX output [1, 84, N], got {tuple(shape)}")
    batch, channels, anchors = shape
    if batch != 1 or channels != 84 or (anchors is not None and int(anchors) <= 0):
        raise ValueError(f"Unexpected ONNX output shape {tuple(shape)}; expected (1, 84, N>0)")


def should_attach_fake_quant(module_name: str, head_module_prefix: str = "model.23") -> bool:
    """Return True if a PyTorch module is outside the FP32 detection head."""
    normalized = module_name.lstrip(".")
    return not (
        normalized == head_module_prefix
        or normalized.startswith(f"{head_module_prefix}.")
        or f".{head_module_prefix}." in normalized
        or normalized.endswith(f".{head_module_prefix}")
    )


def _attach_fake_quant_hooks(model: Any, head_module_prefix: str = "model.23") -> tuple[list[Any], int]:
    """Attach 8-bit STE fake-quant forward hooks to Conv2d/Linear outside head.

    Uses per-tensor min-max observer on activations during training forward
    passes so the model stays cleanly exportable to standard FP32 ONNX before
    static mixed QDQ PTQ.
    """
    import torch
    import torch.nn as nn

    handles: list[Any] = []
    attached = 0

    def _fake_quant_tensor(x: torch.Tensor, *, symmetric: bool) -> torch.Tensor:
        if not x.is_floating_point() or x.numel() == 0:
            return x
        if symmetric:
            max_abs = x.detach().abs().max().clamp(min=1e-6)
            scale = max_abs / 127.0
            return torch.fake_quantize_per_tensor_affine(
                x, float(scale.item()), 0, -128, 127
            )
        x_min = x.detach().min()
        x_max = x.detach().max()
        scale = ((x_max - x_min) / 255.0).clamp(min=1e-6)
        zp = int(torch.round(-x_min / scale).clamp(0, 255).item())
        return torch.fake_quantize_per_tensor_affine(
            x, float(scale.item()), zp, 0, 255
        )

    for name, module in model.named_modules():
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            continue
        if not should_attach_fake_quant(name, head_module_prefix=head_module_prefix):
            continue

        def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
            if not _mod.training or not inputs:
                return inputs
            x = inputs[0]
            if isinstance(x, torch.Tensor):
                return (_fake_quant_tensor(x, symmetric=False),) + inputs[1:]
            return inputs

        handles.append(module.register_forward_pre_hook(_pre_hook))
        attached += 1

    return handles, attached


def run_qat_pipeline(
    cfg: QATConfig,
    *,
    train_ids: Sequence[int],
    calibration_ids: Sequence[int],
    evaluation_ids: Sequence[int],
) -> dict[str, Any]:
    """Execute QAT (or simulated-QAT) fine-tune, FP32 ONNX export, and mixed QDQ PTQ."""
    import onnx
    import pyarrow.parquet as pq
    import torch
    import ultralytics

    validate_split_disjointness(calibration_ids, evaluation_ids, train_ids=train_ids)
    verify(cfg.val_parquet, SHARD)
    verify(cfg.weights_path, WEIGHTS)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(cfg.threads)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    subset_sha256 = compute_subset_sha256(train_ids)

    yolo = ultralytics.YOLO(str(cfg.weights_path))
    hooks: list[Any] = []
    attached_modules = 0
    fake_quant_active = False

    if cfg.use_fake_quant:
        hooks, attached_modules = _attach_fake_quant_hooks(yolo.model)
        fake_quant_active = attached_modules > 0

    t0 = time.perf_counter()
    try:
        yolo.train(
            data=str(cfg.train_data_yaml),
            epochs=cfg.epochs,
            imgsz=cfg.imgsz,
            batch=cfg.batch_size,
            lr0=cfg.lr,
            seed=cfg.seed,
            deterministic=True,
            device=cfg.device,
            project=str(cfg.out_dir),
            name="qat_run",
            exist_ok=True,
            verbose=False,
        )
    finally:
        for h in hooks:
            h.remove()
    wall_time_sec = round(time.perf_counter() - t0, 3)

    fp32_exported = Path(
        yolo.export(
            format="onnx",
            imgsz=cfg.imgsz,
            opset=17,
            simplify=False,
            dynamic=False,
            device="cpu",
        )
    )
    graph = onnx.load(str(fp32_exported)).graph
    input_name = graph.input[0].name
    out_dims = [
        (d.dim_value if d.dim_value > 0 else None)
        for d in graph.output[0].type.tensor_type.shape.dim
    ]
    validate_onnx_output_shape(out_dims)
    head_nodes = find_head_exclusion_nodes(
        [n.name for n in graph.node], marker=cfg.head_exclusion_marker
    )

    batches = pq.ParquetFile(cfg.val_parquet).iter_batches(batch_size=32)
    cal_rows = []
    for batch in batches:
        for row in batch.to_pylist():
            cal_rows.append(row)
            if len(cal_rows) == CALIBRATION:
                break
        if len(cal_rows) == CALIBRATION:
            break
    cal_samples = [prepare(r)[0] for r in cal_rows]

    mode_label = resolve_qat_mode_label(fake_quant_active)
    out_int8 = cfg.out_dir / f"{mode_label}.onnx"
    int8_bytes = quantize_onnx_static_qdq(
        fp32_exported,
        out_int8,
        cal_samples,
        input_name,
        exclude_nodes=head_nodes,
    )

    receipt = {
        "schema": SCHEMA_QAT_RECEIPT,
        "mode_label": mode_label,
        "fake_quant_active": fake_quant_active,
        "fake_quant_modules": attached_modules,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "batch_size": cfg.batch_size,
        "seed": cfg.seed,
        "imgsz": cfg.imgsz,
        "device": cfg.device,
        "train_subset_size": len(train_ids),
        "train_subset_sha256": subset_sha256,
        "weights_sha256": WEIGHTS,
        "calibration_shard_sha256": SHARD,
        "head_exclusions": len(head_nodes),
        "output_shape": out_dims,
        "wall_time_sec": wall_time_sec,
        "onnx_fp32_path": str(fp32_exported),
        "onnx_fp32_bytes": int(fp32_exported.stat().st_size),
        "onnx_int8_path": str(out_int8),
        "onnx_int8_bytes": int(int8_bytes),
    }
    receipt_path = cfg.out_dir / "qat_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Quantization-aware / quantization-simulated fine-tuning and mixed INT8 QDQ export "
            "for YOLO11n (P1-4)."
        )
    )
    parser.add_argument("--weights", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--train-data-yaml", type=Path, default=Path("coco_train_subset.yaml"))
    parser.add_argument("--val-parquet", type=Path, default=Path("val.parquet"))
    parser.add_argument("--train-ids-json", type=Path, default=None)
    parser.add_argument("--paired-records", type=Path, default=Path("results/paired.json"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("/var/tmp/p1-4-edge-quant/qat_out")
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--subset-size", type=int, default=DEFAULT_SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--no-fake-quant",
        action="store_true",
        help="Disable fake-quant observers (honestly labels export as ptq_mixed_int8_finetuned).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print deterministic QAT plan without running training.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = QATConfig(
        weights_path=args.weights,
        train_data_yaml=args.train_data_yaml,
        val_parquet=args.val_parquet,
        out_dir=args.out_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        subset_size=args.subset_size,
        seed=args.seed,
        device=args.device,
        threads=args.threads,
        use_fake_quant=not args.no_fake_quant,
    )
    planned_label = resolve_qat_mode_label(cfg.use_fake_quant)
    if args.dry_run:
        plan = {
            "dry_run": True,
            "schema": SCHEMA_QAT_RECEIPT,
            "planned_mode_label": planned_label,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.train_ids_json is None or not args.train_ids_json.exists():
        raise ValueError("--train-ids-json is required for non-dry-run QAT execution")
    if not args.paired_records.exists():
        raise ValueError(f"Missing paired records file for split check: {args.paired_records}")

    paired = json.loads(args.paired_records.read_text(encoding="utf-8"))
    cal_ids = [int(x) for x in paired["calibration_ids"]]
    eval_ids = [int(r["image_id"]) for r in paired["records"]]
    train_ids = [int(x) for x in json.loads(args.train_ids_json.read_text(encoding="utf-8"))]

    receipt = run_qat_pipeline(
        cfg,
        train_ids=train_ids,
        calibration_ids=cal_ids,
        evaluation_ids=eval_ids,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
