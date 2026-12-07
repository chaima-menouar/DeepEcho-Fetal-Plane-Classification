from __future__ import annotations

import argparse
from pathlib import Path

import torch

from deepecho.model import load_checkpoint


def main():
    p = argparse.ArgumentParser(description="Export a DeepEcho checkpoint to ONNX.")
    p.add_argument("--checkpoint", default="artifacts/best.pt")
    p.add_argument("--output", default="artifacts/deepecho.onnx")
    p.add_argument("--image-size", type=int, default=None)
    args = p.parse_args()
    device = torch.device("cpu")
    model, classes, ckpt = load_checkpoint(args.checkpoint, device)
    size = args.image_size or ckpt.get("image_size", 224)
    dummy = torch.randn(1, 3, size, size, dtype=torch.float32)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(output), export_params=True, opset_version=17,
        do_constant_folding=True, input_names=["images"], output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"Exported {len(classes)} classes to {output}")


if __name__ == "__main__":
    main()
