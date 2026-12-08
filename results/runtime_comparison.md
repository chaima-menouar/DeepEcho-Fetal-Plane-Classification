# Runtime comparison — measured evidence

The final saved Colab benchmark used 30 warm-up iterations and 100 timed iterations at 224 × 224. PyTorch ran on CUDA (Colab T4); ONNX Runtime ran with `CPUExecutionProvider`.

| Batch | PyTorch CUDA mean ms/batch | PyTorch CUDA p50 | PyTorch CUDA p95 | PyTorch CUDA images/s | ONNX CPU mean ms/batch | ONNX CPU p50 | ONNX CPU p95 | ONNX CPU images/s | Max abs logit error |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.0355 | 2.5248 | 4.4223 | 329.4309 | 38.5356 | 34.0042 | 51.6664 | 25.9500 | 1.9073e-06 |
| 8 | 8.7704 | 8.7323 | 9.0242 | 912.1605 | 297.7478 | 263.9323 | 394.2111 | 26.8684 | 4.7684e-06 |
| 32 | 25.5046 | 25.5392 | 25.8799 | 1254.6764 | 1179.3169 | 1065.0879 | 1521.3673 | 27.1344 | 9.0599e-06 |

**Important interpretation:** PyTorch and ONNX Runtime were measured on different devices (GPU versus CPU). These results are useful device-specific measurements but are not a controlled same-device runtime comparison and must not be presented as an ONNX speedup/slowdown. Run both runtimes on the same device, same precision, same inputs and same batch sizes for a fair comparison.

ONNX numerical parity was separately validated in the saved Colab output with maximum absolute logit error 1.689301e-06. TensorRT was not built or benchmarked and remains pending.
