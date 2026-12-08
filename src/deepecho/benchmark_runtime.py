"""Benchmark PyTorch and ONNX Runtime on identical synthetic inputs.

This measures model execution only (preprocessing and image decoding excluded).
Run on the same machine, with identical batch sizes and warm-up/timed iterations.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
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
    model.to(device).eval()
    return model, image_size


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, warmup: int, iterations: int, device: torch.device):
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
    return {
        "mean_ms_per_batch": float(arr.mean()),
        "p50_ms_per_batch": float(np.percentile(arr, 50)),
        "p95_ms_per_batch": float(np.percentile(arr, 95)),
        "throughput_images_per_sec": float((1000.0 * batch_size_global) / arr.mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--onnx", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--output", default="results/runtime_comparison.csv")
    args = p.parse_args()

    global batch_size_global
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable. Use --device cpu or select a GPU runtime.")
    providers = ort.get_available_providers()
    ort_provider = "CUDAExecutionProvider" if device.type == "cuda" else "CPUExecutionProvider"
    if ort_provider not in providers:
        raise RuntimeError(f"{ort_provider} is unavailable in ONNX Runtime. Available: {providers}")

    model, image_size = load_model(args.checkpoint, device)
    session = ort.InferenceSession(args.onnx, providers=[ort_provider, "CPUExecutionProvider"]
                                   if ort_provider == "CUDAExecutionProvider" else ["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    rows = []

    for batch_size in args.batch_sizes:
        if batch_size < 1:
            raise ValueError("Batch sizes must be positive.")
        batch_size_global = batch_size
        rng = np.random.default_rng(42)
        x_np = rng.standard_normal((batch_size, 3, image_size, image_size), dtype=np.float32)
        x_t = torch.from_numpy(x_np).to(device)

        with torch.inference_mode():
            torch_logits = model(x_t).detach().cpu().numpy()
        ort_logits = session.run([output_name], {input_name: x_np})[0]
        max_abs = float(np.max(np.abs(torch_logits - ort_logits)))

        with torch.inference_mode():
            torch_stats = timed(lambda: model(x_t), args.warmup, args.iterations, device)
        ort_device_for_sync = device if ort_provider == "CUDAExecutionProvider" else torch.device("cpu")
        ort_stats = timed(lambda: session.run([output_name], {input_name: x_np}),
                          args.warmup, args.iterations, ort_device_for_sync)
        rows.append({
            "device": args.device,
            "onnxruntime_provider": ort_provider,
            "batch_size": batch_size,
            "image_size": image_size,
            "warmup_iterations": args.warmup,
            "timed_iterations": args.iterations,
            "torch_max_abs_logit_error_vs_onnx": max_abs,
            **{f"pytorch_{k}": v for k, v in torch_stats.items()},
            **{f"onnxruntime_{k}": v for k, v in ort_stats.items()},
        })
        print(json.dumps(rows[-1], indent=2))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved benchmark CSV: {output.resolve()}")


if __name__ == "__main__":
    batch_size_global = 1
    main()
