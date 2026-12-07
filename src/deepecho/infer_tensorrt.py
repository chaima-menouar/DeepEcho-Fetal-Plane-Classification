"""Minimal TensorRT engine deserialization smoke test."""
import argparse, tensorrt as trt
def main():
    p=argparse.ArgumentParser(); p.add_argument("--engine",required=True); a=p.parse_args()
    logger=trt.Logger(trt.Logger.WARNING); runtime=trt.Runtime(logger)
    with open(a.engine,"rb") as f: engine=runtime.deserialize_cuda_engine(f.read())
    if engine is None: raise RuntimeError("Could not deserialize TensorRT engine")
    print("TensorRT engine loaded. Bindings:",engine.num_io_tensors)
if __name__=="__main__": main()
