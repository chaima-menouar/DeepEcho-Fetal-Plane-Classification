from __future__ import annotations

import argparse
from pathlib import Path

import tensorrt as trt


def main():
    p = argparse.ArgumentParser(description="Build a TensorRT engine from the exported ONNX model.")
    p.add_argument("--onnx", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    p.add_argument("--min-batch", type=int, default=1)
    p.add_argument("--opt-batch", type=int, default=8)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--image-size", type=int, default=224)
    args = p.parse_args()
    if not (0 < args.min_batch <= args.opt_batch <= args.max_batch):
        p.error("Require 0 < min-batch <= opt-batch <= max-batch")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    onnx_path = Path(args.onnx)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parsing failed:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if args.precision == "fp16":
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("This GPU does not report fast FP16 support.")
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape("images",
        (args.min_batch, 3, args.image_size, args.image_size),
        (args.opt_batch, 3, args.image_size, args.image_size),
        (args.max_batch, 3, args.image_size, args.image_size))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed.")
    engine_path = Path(args.engine)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    print(f"TensorRT engine saved: {engine_path}")


if __name__ == "__main__":
    main()
