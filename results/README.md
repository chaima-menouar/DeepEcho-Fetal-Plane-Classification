# Experimental results

The following files contain the saved held-out test outputs:
- `test_metrics.json`: test accuracy, macro precision/recall/F1, sample count and checkpoint epoch.
- `test_classification_report.txt`: per-class precision, recall, F1 and support.
- `runtime_comparison.md` and `runtime_comparison.csv`: measured parity evidence and explicitly pending latency/TensorRT measurements.

The confusion matrix is stored in the linked Google Drive reports folder with the model artifacts. The two ONNX files (`deepecho.onnx` and `deepecho.onnx.data`) must be kept together. Do not commit the dataset, raw ultrasound images, or checkpoint weights unless licensing and assessment instructions explicitly permit it.

Current evidence: test set n=1,898; accuracy=95.47%; macro F1=94.88%. ONNX Runtime parity passed with maximum absolute logit error 1.689301e-06 in the saved validation output. Latency measurements and TensorRT engine validation are not yet available.
