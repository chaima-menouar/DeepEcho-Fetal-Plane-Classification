"""Build a TensorRT engine from ONNX; requires NVIDIA TensorRT Python bindings."""
import argparse, tensorrt as trt
def main():
    p=argparse.ArgumentParser(); p.add_argument("--onnx",required=True); p.add_argument("--engine",required=True); p.add_argument("--precision",choices=["fp32","fp16"],default="fp16"); a=p.parse_args()
    logger=trt.Logger(trt.Logger.WARNING); builder=trt.Builder(logger); network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)); parser=trt.OnnxParser(network,logger)
    with open(a.onnx,"rb") as f:
        if not parser.parse(f.read()): raise RuntimeError("\\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config=builder.create_builder_config(); config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2<<30)
    if a.precision=="fp16" and builder.platform_has_fast_fp16: config.set_flag(trt.BuilderFlag.FP16)
    serialized=builder.build_serialized_network(network,config)
    if serialized is None: raise RuntimeError("TensorRT engine build failed")
    open(a.engine,"wb").write(serialized); print("Built engine:",a.engine)
if __name__=="__main__": main()
