# DeepEcho runbook and current execution status

## Current saved run

The private Google Drive folder `DeepEcho_results` contains:
- ResNet-18 checkpoint: `artifacts/best.pt`
- 15-epoch training history: `artifacts/history.json`
- Class mapping: `artifacts/classes.json`
- ONNX model and external tensor data: `artifacts/deepecho.onnx` and `artifacts/deepecho.onnx.data`
- Held-out test report, metrics JSON and confusion-matrix PNG in `reports/`
- Final runtime benchmark CSV: `reports/runtime_comparison_final.csv`

Test set: 1,898 images; accuracy 95.47%; macro F1 94.88%. The saved history has 15 epochs; best checkpoint epoch is 8. ONNX parity passed in the saved validation output with maximum absolute logit error 1.689301e-06.

## Dataset split provenance

The inspected metadata was `FETAL_PLANES_DB_data_no_train.csv`, without a `Train` field. The preparation script therefore used a seeded patient-level 70/15/15 train/validation/test split (seed 42), not an official source Train/Test assignment. The script groups images by `Patient_num` and asserts disjoint patient IDs. Exact patient counts per split were not retained in the inspected Drive artifacts; retain the preparation log or generate a split manifest before final submission. Confirm the assessment's accepted dataset and split protocol.

## Runtime benchmark interpretation

The final benchmark measured PyTorch on CUDA (Colab T4) and ONNX Runtime on CPU, with 30 warm-up and 100 timed iterations at image size 224 and batch sizes 1, 8 and 32. The raw measurements are in `results/runtime_comparison_final.csv`. Because the runtimes used different devices, do not interpret them as a controlled same-device speedup/slowdown. See `results/runtime_comparison.md`.

## Reproducibility caveat

The saved history and checkpoint are retained in Drive. However, the current tracked `src/deepecho/train.py` does not fully match all training details described in the earlier technical PDF (including scheduler/early-stopping and augmentation details). Archive and reconcile the exact training script/configuration used for the saved checkpoint before claiming exact code-level reproducibility.

## TensorRT

TensorRT requires matching NVIDIA TensorRT/CUDA bindings and a compatible NVIDIA GPU. No TensorRT engine or validation result is present in the inspected Drive artifacts. Build and benchmark only on the intended compatible deployment target; do not claim TensorRT results unless actually measured.

## Safety and reporting integrity

Do not invent latency, TensorRT, patient counts or class counts. Keep identifiable patient data, archives and model artifacts out of Git unless licensing and assessment instructions explicitly permit redistribution. This is a research/engineering prototype, not a medical device, and is not intended for diagnosis, screening, triage or clinical decision-making.
