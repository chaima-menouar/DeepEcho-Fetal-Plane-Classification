"""Benchmark PyTorch and ONNX Runtime, allowing separate execution devices.

Synthetic-input model-only benchmark. Preprocessing and image decoding are excluded.
PyTorch and ONNX Runtime devices/providers are recorded independently; comparisons
across different devices must not be interpreted as like-for-like speedups.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torchvision import models


def load_model(checkpoint_path: str, device: torch.device):
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    image_size = int(ck.get("image_size", 224))
    state = ck.get("state_dict", ck.get("model_state_dict"))
    if state is None:
        raise KeyError("Checkpoint must contain 'state_dict' or 'model_state_dict'.")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(state)
    return model.to(device).eval(), image_size


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, warmup: int, iterations: int, device: torch.device, batch_size: int):
    for _ in range(warmup):
        fn()
    sync(device)
    samples = []
    for _ in range(iterations):
        sync(device)
        start = time.perf_counter()
        fn()
        sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    arr = np.asarray(samples, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms_per_batch": mean_ms,
        "p50_ms_per_batch": float(np.percentile(arr, 50)),
        "p95_ms_per_batch": float(np.percentile(arr, 95)),
        "throughput_images_per_sec": float(1000.0 * batch_size / mean_ms),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--onnx", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="PyTorch execution device.")
    p.add_argument("--onnx-provider", choices=["auto", "cpu", "cuda"], default="auto",
                   help="ONNX Runtime provider, independently of the PyTorch device.")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--output", default="results/runtime_comparison.csv")
    args = p.parse_args()

    torch_device = torch.device(args.device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable. Use --device cpu or select a GPU runtime.")

    available = ort.get_available_providers()
    if args.onnx_provider == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(f"CUDAExecutionProvider unavailable. Available: {available}")
        ort_provider = "CUDAExecutionProvider"
    elif args.onnx_provider == "cpu":
        ort_provider = "CPUExecutionProvider"
    else:
        ort_provider = ("CUDAExecutionProvider" if "CUDAExecutionProvider" in available
                        else "CPUExecutionProvider")
    if ort_provider not in available:
        raise RuntimeError(f"{ort_provider} unavailable. Available: {available}")

    if args.device == "cuda" and ort_provider == "CPUExecutionProvider":
        print("NOTE: PyTorch will run on CUDA; ONNX Runtime will run on CPU. "
              "These are separate-device measurements, not a direct same-device speed comparison.")

    model, image_size = load_model(args.checkpoint, torch_device)
    session_providers = ([ort_provider, "CPUExecutionProvider"]
                         if ort_provider == "CUDAExecutionProvider"
                         else ["CPUExecutionProvider"])
    session = ort.InferenceSession(args.onnx, providers=session_providers)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    ort_sync_device = (torch_device if ort_provider == "CUDAExecutionProvider"
                       else torch.device("cpu"))
    rows = []

    for batch_size in args.batch_sizes:
        if batch_size < 1:
            raise ValueError("Batch sizes must be positive.")
        x_np = np.random.default_rng(42).standard_normal(
            (batch_size, 3, image_size, image_size), dtype=np.float32
        )
        x_t = torch.from_numpy(x_np).to(torch_device)

        with torch.inference_mode():
            torch_logits = model(x_t).detach().cpu().numpy()
        ort_logits = session.run([output_name], {input_name: x_np})[0]
        max_abs = float(np.max(np.abs(torch_logits - ort_logits)))

        with torch.inference_mode():
            torch_stats = timed(lambda: model(x_t), args.warmup, args.iterations,
                                torch_device, batch_size)
        ort_stats = timed(lambda: session.run([output_name], {input_name: x_np}),
                          args.warmup, args.iterations, ort_sync_device, batch_size)

        row = {
            "pytorch_device": args.device,
            "onnxruntime_provider": ort_provider,
            "batch_size": batch_size,
            "image_size": image_size,
            "warmup_iterations": args.warmup,
            "timed_iterations": args.iterations,
            "max_abs_logit_error": max_abs,
            **{f"pytorch_{k}": v for k, v in torch_stats.items()},
            **{f"onnxruntime_{k}": v for k, v in ort_stats.items()},
        }
        rows.append(row)
        print(json.dumps(row, indent=2))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved benchmark CSV: {output.resolve()}")


if __name__ == "__main__":
    main()
