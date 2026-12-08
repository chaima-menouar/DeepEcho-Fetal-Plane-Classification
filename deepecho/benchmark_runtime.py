from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from deepecho.model import load_checkpoint


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(fn, device: torch.device, warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    synchronize(device)
    samples = []
    for _ in range(iterations):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": statistics.mean(samples),
        "p50_ms": statistics.median(samples),
        "p95_ms": float(np.percentile(samples, 95)),
        "images_per_second": 1000.0 / statistics.mean(samples),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark PyTorch and ONNX Runtime on identical synthetic inputs.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--onnx", required=True)
    p.add_argument("--output", default="results/runtime_comparison.csv")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads when --device=cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device=cuda requested but CUDA is unavailable")
    if args.warmup < 1 or args.iterations < 5 or any(b < 1 for b in args.batch_sizes):
        p.error("Use warmup >= 1, iterations >= 5, and positive batch sizes")

    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    model, classes, checkpoint = load_checkpoint(args.checkpoint, device)
    image_size = int(checkpoint.get("image_size", 224))

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install onnxruntime before benchmarking ONNX Runtime") from exc

    available = ort.get_available_providers()
    if device.type == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                "ONNX Runtime CUDAExecutionProvider is unavailable. Install a CUDA-compatible "
                "onnxruntime-gpu build, or rerun with --device cpu for a fair CPU comparison. "
                f"Available providers: {available}"
            )
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ort_device = "cuda"
    else:
        providers = ["CPUExecutionProvider"]
        ort_device = "cpu"

    session = ort.InferenceSession(args.onnx, providers=providers)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    rows = []
    for batch in args.batch_sizes:
        x = torch.randn(batch, 3, image_size, image_size, device=device, dtype=torch.float32)
        x_np = x.detach().cpu().numpy()

        with torch.inference_mode():
            torch_result = model(x)
        ort_result = session.run([output_name], {input_name: x_np})[0]
        max_abs_error = float(np.max(np.abs(torch_result.detach().cpu().numpy() - ort_result)))

        with torch.inference_mode():
            torch_stats = measure(lambda: model(x), device, args.warmup, args.iterations)
        ort_stats = measure(lambda: session.run([output_name], {input_name: x_np}), torch.device("cpu"), args.warmup, args.iterations)

        for runtime, runtime_device, stats in (
            ("PyTorch", device.type, torch_stats),
            ("ONNX Runtime", ort_device, ort_stats),
        ):
            rows.append({
                "runtime": runtime,
                "device": runtime_device,
                "batch_size": batch,
                "image_size": image_size,
                "warmup_iterations": args.warmup,
                "timed_iterations": args.iterations,
                "mean_ms_per_batch": round(stats["mean_ms"], 4),
                "p50_ms_per_batch": round(stats["p50_ms"], 4),
                "p95_ms_per_batch": round(stats["p95_ms"], 4),
                "images_per_second": round(stats["images_per_second"] * batch, 2),
                "max_abs_logit_error_vs_pytorch": round(max_abs_error, 10),
                "classes": len(classes),
            })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote measured runtime results to {output}")
    print(f"ONNX Runtime provider: {providers}; class count: {len(classes)}")


if __name__ == "__main__":
    main()
