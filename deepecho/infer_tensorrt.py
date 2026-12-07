from __future__ import annotations

import argparse
import json

import numpy as np
import tensorrt as trt
from PIL import Image
import torch
from torchvision import transforms

from deepecho.data import IMAGENET_MEAN, IMAGENET_STD


def main():
    p = argparse.ArgumentParser(description="Run one image through a TensorRT engine.")
    p.add_argument("--engine", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--classes", required=True, help="classes.json generated during training")
    p.add_argument("--image-size", type=int, default=224)
    args = p.parse_args()
    with open(args.classes, encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    x = tf(Image.open(args.image).convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(args.engine, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError("Could not deserialize TensorRT engine.")
    context = engine.create_execution_context()
    input_name, output_name = engine.get_tensor_name(0), engine.get_tensor_name(1)
    context.set_input_shape(input_name, x.shape)
    y_shape = tuple(context.get_tensor_shape(output_name))
    y = np.empty(y_shape, dtype=np.float32)
    x_gpu = torch.from_numpy(x).cuda()
    y_gpu = torch.empty(y_shape, dtype=torch.float32, device="cuda")
    context.set_tensor_address(input_name, x_gpu.data_ptr())
    context.set_tensor_address(output_name, y_gpu.data_ptr())
    stream = torch.cuda.current_stream()
    if not context.execute_async_v3(stream.cuda_stream):
        raise RuntimeError("TensorRT inference execution failed.")
    torch.cuda.synchronize()
    logits = y_gpu.cpu().numpy()[0]
    pred = int(np.argmax(logits))
    print(json.dumps({"class": classes[pred], "class_index": pred,
                      "logits": logits.tolist()}, indent=2))


if __name__ == "__main__":
    main()
