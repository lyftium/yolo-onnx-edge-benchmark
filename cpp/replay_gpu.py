"""Kaggle GPU script. All timed inputs and outputs stay on device."""

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0), flush=True)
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

root = next(Path("/kaggle/input").rglob("yolo11n.onnx")).parent
data = np.load(root / "images.npz")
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
for mode in ("fp32", "fp16_allowed"):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse((root / "yolo11n.onnx").read_bytes()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if mode == "fp16_allowed":
        config.set_flag(trt.BuilderFlag.FP16)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    src = network.get_input(0).name
    dst = network.get_output(0).name
    assert tuple(engine.get_tensor_shape(dst)) == (1, 84, 2100)
    assert engine.get_tensor_dtype(dst) == trt.float32
    output = torch.empty((64, 84, 2100), device="cuda")
    times = []
    for i in range(-20, 64 * 5):
        j = i % 64
        assert ctx.set_tensor_address(src, inputs[j].data_ptr())
        assert ctx.set_tensor_address(dst, output[j].data_ptr())
        stream.synchronize()
        start = time.perf_counter_ns()
        ok = ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        if not ok:
            raise RuntimeError("Inference failed")
        if i >= 0:
            times.append((time.perf_counter_ns() - start) / 1e6)
    assert torch.isfinite(output).all()
    np.save(mode + ".npy", output.cpu().numpy())
    report["runs"][mode] = times
    print(mode, np.percentile(times, [50, 95]), flush=True)
    del ctx, engine, runtime
Path("timings.json").write_text(json.dumps(report))
