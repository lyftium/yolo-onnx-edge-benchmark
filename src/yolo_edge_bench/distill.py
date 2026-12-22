"""Reproducible Teacher -> Student Knowledge Distillation benchmark for edge target classification.

Evaluates a controlled 3-way ablation on a deterministic 6-class noisy EO/IR-like
target-chip dataset (32x32 single-channel patches with clutter, speckle noise,
contrast jitter, and sub-pixel shift):

  1. Teacher (4-block residual ConvNet, ~480K params)
  2. Student Scratch (depthwise-separable edge CNN, ~28K params, CE only)
  3. Student Distilled (same ~28K student trained with Hinton temperature-scaled
     KL logit distillation + intermediate cosine feature-map alignment)

Both Teacher and Distilled Student are exported to ONNX and profiled with
ONNX Runtime CPU Execution Provider to report real footprint (KB/MB), p50/p95
latency, accuracy, macro-F1, and parameter compression ratio.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

CLASS_NAMES: tuple[str, ...] = (
    "fixed_wing",
    "quadrotor",
    "helicopter",
    "ground_vehicle",
    "decoy_flare",
    "background_clutter",
)


def _render_target_patch(class_id: int, rng: np.random.Generator, size: int = 32) -> np.ndarray:
    """Synthesize a noisy 32x32 EO/IR-like target chip with shift, rotation, and contrast jitter."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size * 0.5 + float(rng.uniform(-4.0, 4.0))
    cy = size * 0.5 + float(rng.uniform(-4.0, 4.0))
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    scale = float(rng.uniform(0.78, 1.22))
    ct, st = math.cos(theta), math.sin(theta)

    dx = (xx - cx) / scale
    dy = (yy - cy) / scale
    rx = ct * dx + st * dy
    ry = -st * dx + ct * dy

    # Structured low-frequency thermal background gradient + clutter
    gx = float(rng.uniform(-0.18, 0.18))
    gy = float(rng.uniform(-0.18, 0.18))
    bg = 0.25 + gx * (xx / size - 0.5) + gy * (yy / size - 0.5)
    signal = np.zeros((size, size), dtype=np.float32)

    if class_id == 0:
        # Fixed-wing: elongated fuselage + swept main wing + tailplane
        fuselage = np.exp(-((rx / 8.5) ** 2 + (ry / 1.5) ** 2))
        wing = np.exp(-(((rx + 0.35 * np.abs(ry)) / 1.8) ** 2 + (ry / 9.0) ** 2))
        tail = np.exp(-(((rx + 6.0) / 1.4) ** 2 + (ry / 3.8) ** 2))
        signal = np.maximum.reduce([fuselage, 0.9 * wing, 0.75 * tail])
    elif class_id == 1:
        # Quadrotor: central hub + 4 diagonal rotor hot-spots
        hub = np.exp(-((rx / 2.4) ** 2 + (ry / 2.4) ** 2))
        rotors = np.zeros_like(hub)
        for sx in (-4.8, 4.8):
            for sy in (-4.8, 4.8):
                rotors = np.maximum(
                    rotors, 0.85 * np.exp(-(((rx - sx) / 1.7) ** 2 + ((ry - sy) / 1.7) ** 2))
                )
        signal = np.maximum(hub, rotors)
    elif class_id == 2:
        # Helicopter: compact cabin + long thin main rotor + tail boom
        cabin = np.exp(-((rx / 4.2) ** 2 + (ry / 2.6) ** 2))
        rotor = 0.75 * np.exp(-((rx / 10.5) ** 2 + (ry / 0.85) ** 2))
        boom = 0.70 * np.exp(-(((rx + 5.8) / 4.2) ** 2 + (ry / 1.0) ** 2))
        signal = np.maximum.reduce([cabin, rotor, boom])
    elif class_id == 3:
        # Ground vehicle: rectangular hull + hot engine bay
        hull = ((np.abs(rx) <= 6.5) & (np.abs(ry) <= 3.6)).astype(np.float32) * 0.72
        engine = 0.95 * np.exp(-(((rx - 3.2) / 2.2) ** 2 + (ry / 2.2) ** 2))
        signal = np.maximum(hull, engine)
    elif class_id == 4:
        # Decoy flare: intense compact isotropic bloom + trailing smoke plume
        core = 1.25 * np.exp(-((rx / 2.3) ** 2 + (ry / 2.3) ** 2))
        plume = 0.55 * np.exp(-(((rx + 4.5) / 4.8) ** 2 + (ry / 2.1) ** 2)) * (rx < 1.0)
        signal = np.maximum(core, plume)
    else:
        # Background clutter: random diffuse blobs & streaks (no coherent target)
        for _ in range(3):
            bx = float(rng.uniform(-9.0, 9.0))
            by = float(rng.uniform(-9.0, 9.0))
            sig = float(rng.uniform(2.5, 6.0))
            amp = float(rng.uniform(0.25, 0.65))
            signal = np.maximum(
                signal, amp * np.exp(-(((rx - bx) / sig) ** 2 + ((ry - by) / sig) ** 2))
            )

    contrast = float(rng.uniform(0.45, 1.05))
    img = bg + contrast * signal
    # Multiplicative speckle + additive sensor read noise (EO/IR degradation)
    speckle = rng.normal(1.0, 0.14, size=(size, size)).astype(np.float32)
    read_noise = rng.normal(0.0, 0.24, size=(size, size)).astype(np.float32)
    img = np.clip(img * speckle + read_noise, 0.0, 1.5)
    return img


def generate_eoir_target_dataset(
    n_train: int = 1200,
    n_test: int = 600,
    seed: int = 42,
    size: int = 32,
) -> dict[str, np.ndarray]:
    """Generate deterministic class-balanced train/test splits of 32x32 noisy target chips."""
    rng_train = np.random.default_rng(seed)
    rng_test = np.random.default_rng(seed + 10_000)
    n_classes = len(CLASS_NAMES)

    def _make_split(n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        xs = np.empty((n_samples, 1, size, size), dtype=np.float32)
        ys = np.empty((n_samples,), dtype=np.int64)
        for idx in range(n_samples):
            cls = idx % n_classes
            xs[idx, 0] = _render_target_patch(cls, rng, size=size)
            ys[idx] = cls
        perm = rng.permutation(n_samples)
        return xs[perm], ys[perm]

    x_train, y_train = _make_split(n_train, rng_train)
    x_test, y_test = _make_split(n_test, rng_test)
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
    }


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s: list[float] = []
    for cls in range(n_classes):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def run_distillation_benchmark(
    n_train: int = 1500,
    n_test: int = 600,
    teacher_epochs: int = 18,
    student_epochs: int = 18,
    temperature: float = 3.0,
    alpha_kl: float = 0.65,
    alpha_feat: float = 0.35,
    seed: int = 42,
    threads: int = 4,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Train Teacher, Student-Scratch, and Student-Distilled; export & profile ONNX Runtime."""
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

    ds = generate_eoir_target_dataset(n_train=n_train, n_test=n_test, seed=seed)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(ds["x_train"]), torch.from_numpy(ds["y_train"])),
        batch_size=64,
        shuffle=True,
    )
    x_test_t = torch.from_numpy(ds["x_test"]).to(device)
    y_test_np = ds["y_test"]
    n_classes = len(CLASS_NAMES)

    class ResBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_c)
            self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_c)
            self.skip = (
                nn.Sequential(
                    nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_c),
                )
                if stride != 1 or in_c != out_c
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return F.relu(out + self.skip(x))

    class TeacherNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            self.stage1 = ResBlock(32, 64, stride=2)
            self.stage2 = ResBlock(64, 128, stride=2)
            self.stage3 = ResBlock(128, 128, stride=2)
            self.head = nn.Linear(128, n_classes)

        def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.stage3(self.stage2(self.stage1(self.stem(x))))
            feat = h.mean(dim=(2, 3))
            return self.head(feat), feat

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits, _ = self.forward_features(x)
            return logits

    class DSConv(nn.Module):
        def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
            super().__init__()
            self.dw = nn.Conv2d(
                in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False
            )
            self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
            self.bn = nn.BatchNorm2d(out_c)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.bn(self.pw(self.dw(x))))

    class EdgeStudentNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(),
            )
            self.b1 = DSConv(16, 32, stride=2)
            self.b2 = DSConv(32, 64, stride=2)
            self.b3 = DSConv(64, 64, stride=1)
            self.head = nn.Linear(64, n_classes)

        def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.b3(self.b2(self.b1(self.stem(x))))
            feat = h.mean(dim=(2, 3))
            return self.head(feat), feat

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits, _ = self.forward_features(x)
            return logits

    def _eval_model(model: nn.Module) -> dict[str, float]:
        model.eval()
        with torch.no_grad():
            logits = model(x_test_t)
            preds = logits.argmax(dim=1).cpu().numpy()
        acc = float(np.mean(preds == y_test_np))
        macro_f1 = compute_macro_f1(y_test_np, preds, n_classes)
        return {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}

    def _profile_onnx(model: nn.Module, name: str, work_dir: Path) -> dict[str, Any]:
        model_cpu = model.to("cpu").eval()
        onnx_path = work_dir / f"{name}.onnx"
        dummy = torch.randn(1, 1, 32, 32)
        torch.onnx.export(
            model_cpu,
            (dummy,),
            str(onnx_path),
            input_names=["patch"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        size_kb = onnx_path.stat().st_size / 1024.0
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        sample = ds["x_test"][:1]
        for _ in range(30):
            sess.run(None, {"patch": sample})
        times_us: list[float] = []
        for _ in range(300):
            t0 = time.perf_counter()
            sess.run(None, {"patch": sample})
            times_us.append((time.perf_counter() - t0) * 1e6)
        arr = np.array(times_us)
        return {
            "onnx_size_kb": round(size_kb, 1),
            "ort_cpu_p50_us": round(float(np.percentile(arr, 50)), 2),
            "ort_cpu_p95_us": round(float(np.percentile(arr, 95)), 2),
        }

    # 1. Train Teacher
    torch.manual_seed(seed)
    teacher = TeacherNet().to(device)
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=teacher_epochs)
    for _ in range(teacher_epochs):
        teacher.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_t.zero_grad()
            loss = F.cross_entropy(teacher(xb), yb)
            loss.backward()
            opt_t.step()
        sched_t.step()
    teacher_metrics = _eval_model(teacher)

    # 2. Train Student from Scratch (identical init seed)
    torch.manual_seed(seed + 1)
    student_scratch = EdgeStudentNet().to(device)
    opt_s = torch.optim.AdamW(student_scratch.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=student_epochs)
    for _ in range(student_epochs):
        student_scratch.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_s.zero_grad()
            loss = F.cross_entropy(student_scratch(xb), yb)
            loss.backward()
            opt_s.step()
        sched_s.step()
    scratch_metrics = _eval_model(student_scratch)

    # 3. Train Student with Knowledge Distillation (Logit KL + Feature Cosine Projection)
    torch.manual_seed(seed + 1)
    student_kd = EdgeStudentNet().to(device)
    feat_proj = nn.Linear(64, 128, bias=False).to(device)
    opt_kd = torch.optim.AdamW(
        list(student_kd.parameters()) + list(feat_proj.parameters()),
        lr=3.5e-3,
        weight_decay=1e-4,
    )
    sched_kd = torch.optim.lr_scheduler.CosineAnnealingLR(opt_kd, T_max=student_epochs)
    teacher.eval()
    for _ in range(student_epochs):
        student_kd.train()
        feat_proj.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            with torch.no_grad():
                t_logits, t_feat = teacher.forward_features(xb)
            s_logits, s_feat = student_kd.forward_features(xb)

            ce_loss = F.cross_entropy(s_logits, yb)
            kl_loss = (
                F.kl_div(
                    F.log_softmax(s_logits / temperature, dim=1),
                    F.softmax(t_logits / temperature, dim=1),
                    reduction="batchmean",
                )
                * (temperature**2)
            )
            proj_feat = feat_proj(s_feat)
            feat_loss = 1.0 - F.cosine_similarity(proj_feat, t_feat, dim=1).mean()
            loss = (1.0 - alpha_kl) * ce_loss + alpha_kl * kl_loss + alpha_feat * feat_loss

            opt_kd.zero_grad()
            loss.backward()
            opt_kd.step()
        sched_kd.step()
    kd_metrics = _eval_model(student_kd)

    work_dir = Path("artifacts/distill")
    work_dir.mkdir(parents=True, exist_ok=True)
    teacher_ort = _profile_onnx(teacher, "teacher_resnet", work_dir)
    student_ort = _profile_onnx(student_kd, "student_edge_kd", work_dir)

    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student_kd.parameters())

    receipt: dict[str, Any] = {
        "schema": "lyftium.edge_distillation_benchmark.v1",
        "dataset": {
            "name": "synthetic_eoir_target_chips_32x32",
            "n_classes": n_classes,
            "classes": list(CLASS_NAMES),
            "n_train": n_train,
            "n_test": n_test,
            "seed": seed,
        },
        "distillation_config": {
            "teacher_epochs": teacher_epochs,
            "student_epochs": student_epochs,
            "temperature": temperature,
            "alpha_kl": alpha_kl,
            "alpha_feat": alpha_feat,
            "threads": threads,
        },
        "models": {
            "teacher_resnet": {
                "params": teacher_params,
                **teacher_metrics,
                **teacher_ort,
            },
            "student_scratch": {
                "params": student_params,
                **scratch_metrics,
                **student_ort,
            },
            "student_distilled": {
                "params": student_params,
                **kd_metrics,
                **student_ort,
            },
        },
        "summary": {
            "param_compression_ratio": round(teacher_params / max(1, student_params), 2),
            "onnx_size_reduction_ratio": round(
                teacher_ort["onnx_size_kb"] / max(0.1, student_ort["onnx_size_kb"]), 2
            ),
            "ort_speedup_vs_teacher": round(
                teacher_ort["ort_cpu_p50_us"] / max(0.1, student_ort["ort_cpu_p50_us"]), 2
            ),
            "kd_accuracy_delta_vs_scratch": round(
                kd_metrics["accuracy"] - scratch_metrics["accuracy"], 4
            ),
            "kd_macro_f1_delta_vs_scratch": round(
                kd_metrics["macro_f1"] - scratch_metrics["macro_f1"], 4
            ),
            "teacher_retention_pct": round(
                100.0 * kd_metrics["accuracy"] / max(1e-6, teacher_metrics["accuracy"]), 2
            ),
        },
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Teacher -> Student Knowledge Distillation benchmark & ONNX export."
    )
    parser.add_argument("--n-train", type=int, default=1500)
    parser.add_argument("--n-test", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/distillation_benchmark.json"))
    args = parser.parse_args()

    receipt = run_distillation_benchmark(
        n_train=args.n_train,
        n_test=args.n_test,
        teacher_epochs=args.epochs,
        student_epochs=args.epochs,
        seed=args.seed,
        threads=args.threads,
        out_path=args.out,
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
