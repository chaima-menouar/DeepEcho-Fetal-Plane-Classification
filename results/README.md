# Experimental results

This directory stores generated, dataset-specific results. No scores are committed until the corresponding experiment has actually completed.

Expected outputs:
- `metrics.json`: held-out test metrics and per-class report
- `confusion_matrix.png`: held-out confusion matrix
- `runtime_comparison.csv`: PyTorch / ONNX Runtime / TensorRT latency and output-agreement measurements
- `class_counts.csv`: per-split class counts

Record the dataset source/version, patient-level split policy, random seed, software versions, GPU model, image size, batch size and exact commands. Do not include patient-identifiable information or raw ultrasound images.
