from __future__ import annotations

import argparse

import numpy as np
import onnxruntime as ort
import torch

from deepecho.model import load_checkpoint


def main():
    p = argparse.ArgumentParser(description="Compare ONNX Runtime and PyTorch outputs.")
    p.add_argument("--onnx", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--atol", type=float, default=1e-4)
    args = p.parse_args()
    model, _, ckpt = load_checkpoint(args.checkpoint, torch.device("cpu"))
    size = ckpt.get("image_size", 224)
    sample = torch.randn(2, 3, size, size)
    with torch.inference_mode():
        expected = model(sample).numpy()
    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    actual = session.run(["logits"], {"images": sample.numpy()})[0]
    max_error = float(np.max(np.abs(expected - actual)))
    print(f"Maximum absolute error: {max_error:.8g}")
    if not np.allclose(expected, actual, atol=args.atol, rtol=1e-3):
        raise SystemExit("ONNX parity check failed.")
    print("ONNX parity check passed.")


if __name__ == "__main__":
    main()
