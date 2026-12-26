# Runnable ML CI regression loop

This repository runs a deterministic ML CI gate on every pull request and push to `main`.

## Loop

```text
protocol + pinned input hashes (shard_sha256, weights_sha256, thresholds, seeds)
  -> eval_config_sha256 (64-hex canonical SHA-256)
  -> deterministic rescoring of committed per-image paired records (results/paired.json)
  -> precision summary (lyftium.edge_precision_modes.v1)
  -> existing registry & MLflow reproducibility checks (yolo-edge-gate, yolo-edge-mlflow --dry-run)
  -> yolo-edge-regress against frozen results/regression_baseline.json
  -> pass / fail PR + regression-gate-report artifact
```

## Why F1 comes from paired labelled records

`results/edge_benchmark.json` (`lyftium.yolo_edge_benchmark.v1`) records single-image `bus.jpg` parity (`recall_vs_ref`, `mean_matched_iou`) and has **no F1**.
`yolo-edge-regress` therefore reads `results/regression_baseline.json` (`lyftium.edge_precision_modes.v1`), built from the 512-image paired COCO validation shard (`results/paired.json`, 3,767 objects, conf 0.25, greedy same-class match IoU >= 0.5).
If `--baseline results/edge_benchmark.json` is passed explicitly, the gate runs in latency-only mode and records `"f1_checked": false`.

The knowledge-distillation student in `results/distillation_benchmark.json` is a classifier on synthetic 32x32 EO/IR chips, not a COCO detector; it remains in `separate_blocks` and is never mixed into detection F1 rows.

## Config fingerprint separation

`results/model_registry.json` keeps its existing 16-hex `config_sha256` from `registry.config_fingerprint` (which hashes hardware and runtime versions) so the existing CI parity assertion (`reg_disk == reg_live`) stays unchanged.
The regression loop uses a separate full 64-hex `eval_config_sha256` over the evaluation protocol and pinned input hashes only, so runs on different hosts remain comparable on F1 while latency checks require an identical `hardware_label`.

## Commands

```sh
# 1. Rebuild candidate precision summary from committed per-image records
yolo-edge-regress --build-from-paired results/paired.json --out /tmp/precision_modes.json

# 2. Verify registry and MLflow export reproducibility
yolo-edge-gate --input results/edge_benchmark.json --out /tmp/reg.json
yolo-edge-mlflow --dry-run --out /tmp/mlflow.json

# 3. Run the regression gate against the frozen baseline
yolo-edge-regress \
  --baseline results/regression_baseline.json \
  --candidate /tmp/precision_modes.json \
  --max-f1-drop 0.01 \
  --max-p95-regression-pct 10 \
  --out results/regression_gate_report.json
```

CI does not rerun ONNX inference because the pinned shard and weights are external downloads and shared CI runners produce noisy latency. Full inference reruns remain a manual step documented in `docs/paired-coco.md`.
