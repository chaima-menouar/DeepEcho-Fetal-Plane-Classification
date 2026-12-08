# Runtime comparison — measured evidence only

| Runtime | Output agreement | Latency |
|---|---|---|
| PyTorch CPU | Reference output used by the validation script | Not measured |
| ONNX Runtime CPU | Parity check passed; maximum absolute logit error = 1.689301e-06 (saved Colab output) | Not measured |
| TensorRT | No engine or validation output found in the inspected Drive artifacts | Not measured |

The validation script uses CPU providers for both PyTorch and ONNX Runtime. The Colab notebook showed a T4 runtime, but that does not establish a T4 latency measurement. Do not report estimated values as measured results.

**Pending:** benchmark with warm-up and repeated runs on identical hardware, input size, batch size and precision; report mean and p50/p95 latency. Build TensorRT only on a compatible NVIDIA/CUDA/TensorRT environment and compare its logits with the same PyTorch reference.
