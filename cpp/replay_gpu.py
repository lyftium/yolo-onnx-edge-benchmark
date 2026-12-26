"""TensorRT replay. Explicit input paths use the installed stack offline."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def load_bundle(root):
    model = (root / "yolo11n.onnx").read_bytes()
    if not model:
        raise ValueError("Empty model")
    with np.load(root / "images.npz", allow_pickle=False) as archive:
        images, ids = archive["images"], archive["ids"]
    if images.shape != (64, 3, 320, 320) or images.dtype != np.uint8:
        raise ValueError("Expected 64 RGB uint8 images at 320x320")
    if ids.shape != (64,) or ids.dtype.kind not in "iu" or len(set(ids.tolist())) != 64:
        raise ValueError("Expected 64 unique integer IDs")
    return {"images": images, "ids": ids}, {
        "model_sha256": hashlib.sha256(model).hexdigest(),
        "pixels_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.input is None and not Path("/kaggle/input").is_dir():
        parser.error("Supply --input outside Kaggle")
    root = args.input or next(Path("/kaggle/input").rglob("yolo11n.onnx")).parent
    data, manifest = load_bundle(root)
    if args.check:
        print(json.dumps(manifest))
        return
    if args.input and not args.out:
        parser.error("Use --out for a fresh run directory")
    out = args.out or Path.cwd()
    if args.out and out.exists():
        parser.error("Output directory already exists")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if args.input is None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--extra-index-url",
                "https://pypi.nvidia.com",
                "tensorrt-cu12==10.13.3.9",
            ],
            check=True,
        )

    import tensorrt as trt

    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    board = Path("/proc/device-tree/model")
    if board.is_file():
        manifest["board"] = board.read_bytes().rstrip(b"\0").decode(errors="replace")
    order = ["fp32", "fp16_allowed"]
    if args.reverse:
        order.reverse()
    inputs = torch.from_numpy(data["images"].astype(np.float32) / 255).cuda()
    logger = trt.Logger(trt.Logger.WARNING)
    stream = torch.cuda.current_stream()
    report = dict(
        device=torch.cuda.get_device_name(0),
        trt=trt.__version__,
        torch=torch.__version__,
        ids=data["ids"].tolist(),
        runs={},
    )
    report.update(manifest)
    report["order"] = order
    for mode in order:
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse((root / "yolo11n.onnx").read_bytes()):
            raise RuntimeError(
                [str(parser.get_error(i)) for i in range(parser.num_errors)]
            )
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        if mode == "fp16_allowed":
            config.set_flag(trt.BuilderFlag.FP16)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("Engine build failed")
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(plan)
        ctx = engine.create_execution_context()
        src = network.get_input(0).name
        dst = network.get_output(0).name
        if tuple(engine.get_tensor_shape(dst)) != (1, 84, 2100):
            raise ValueError("Unexpected YOLO head")
        if (
            engine.get_tensor_dtype(dst) != trt.float32
            or engine.get_tensor_dtype(src) != trt.float32
            or tuple(engine.get_tensor_shape(src)) != (1, 3, 320, 320)
        ):
            raise ValueError("Unexpected engine IO")
        output = torch.empty((64, 84, 2100), device="cuda")
        times = []
        for i in range(-20, 64 * 5):
            j = i % 64
            if not ctx.set_tensor_address(src, inputs[j].data_ptr()):
                raise RuntimeError("Input binding failed")
            if not ctx.set_tensor_address(dst, output[j].data_ptr()):
                raise RuntimeError("Output binding failed")
            stream.synchronize()
            start = time.perf_counter_ns()
            ok = ctx.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            if not ok:
                raise RuntimeError("Inference failed")
            if i >= 0:
                times.append((time.perf_counter_ns() - start) / 1e6)
        if not torch.isfinite(output).all():
            raise ValueError("Nonfinite output")
        np.save(out / (mode + ".npy"), output.cpu().numpy())
        report["runs"][mode] = times
        print(mode, np.percentile(times, [50, 95]), flush=True)
        del ctx, engine, runtime
    (out / "timings.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
