# Offline TensorRT validation on a Jetson

**Hardware status: pending.** The input checks and scorer were exercised on a development host. The [Tesla T4 experiment](gpu.md) measures a different GPU. No Jetson performance figure is available.

## Question

Does the latency difference between FP32 and FP16 persist when the order of engine execution changes? Two fresh builds in opposite orders help identify unstable measurements. This protocol does not isolate clock changes, engine tactic selection or thermal effects.

## Prepare on the workstation

Use the [same COCO setup](paired-coco.md) to create the 320-pixel FP32 export and validation shard. From the repository root run

```sh
python cpp/prepare_gpu.py scratch/val.parquet scratch/images.npz
python cpp/replay_gpu.py --input scratch --check
```

The check reads the 64 images and prints fingerprints of model bytes and decoded pixels. It does not parse the model or require a GPU. Copy only the script, images.npz and yolo11n.onnx to the device. Keep the two input files together in a directory named bundle. Compare the fingerprints on the two machines.

## Run on the device

Use an environment with Python 3.10+, NumPy, CUDA-enabled PyTorch and TensorRT 10 compatible with the installed JetPack. Explicit input mode never installs packages. Record the board, JetPack release, power mode, cooling, ambient conditions and competing workload. Save the output of tegrastats during both runs when available. Leave clocks and power policy unchanged.

```sh
python replay_gpu.py --input bundle --check
python replay_gpu.py --input bundle --out forward
python replay_gpu.py --input bundle --out reverse --reverse
```

Use new directories each time. The script builds engines locally, performs 20 warmups per engine and times five passes of 64 device-resident images. It checks the tensor layout and records the GPU, TensorRT and Torch versions, engine order and board model when exposed by the OS. It excludes camera capture, host transfers and filtering. For a deployment decision, repeat under sustained load and measure the whole camera pipeline separately.

## Score on the workstation

Copy the two output directories under scratch, then run

```sh
python cpp/score_gpu.py scratch/val.parquet scratch/forward
python cpp/score_gpu.py scratch/val.parquet scratch/reverse
python cpp/compare_order.py scratch/forward/scored.json scratch/reverse/scored.json
```

The scorer verifies the shard and compares reconstructed pixels with the run fingerprint. Each report is created once alongside the raw outputs. The comparison rejects mismatched inputs, environments and engine order. Check the median of each pass, p95 and the number of images whose detection counts changed. Matching counts do not guarantee identical boxes. Keep raw predictions private.
