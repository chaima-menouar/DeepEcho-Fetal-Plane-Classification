# Saved experiment summary

**Project:** DeepEcho — fetal ultrasound still-image plane classification  
**Run date:** 8 December 2026  
**Backbone:** ResNet-18 (ImageNet-pretrained)  
**Input:** RGB, 224 × 224  
**Random seed:** 42  
**Training history:** 15 recorded epochs; best checkpoint selected at epoch 8  
**Best recorded validation accuracy:** 95.14%  
**Held-out test samples:** 1,898  
**Classes:** Fetal abdomen, Fetal brain, Fetal femur, Fetal thorax, Maternal cervix, Other

## Test metrics

| Metric | Value |
|---|---:|
| Accuracy | 95.47% |
| Macro precision | 94.02% |
| Macro recall | 95.86% |
| Macro F1 | 94.88% |

Per-class F1 from the saved classification report:

| Class | F1 | Support |
|---|---:|---:|
| Fetal abdomen | 0.92 | 96 |
| Fetal brain | 0.99 | 453 |
| Fetal femur | 0.90 | 165 |
| Fetal thorax | 0.94 | 273 |
| Maternal cervix | 1.00 | 266 |
| Other | 0.93 | 645 |

## Dataset split

The inspected metadata file was `FETAL_PLANES_DB_data_no_train.csv` and did not contain a `Train` field. The repository preparation script therefore uses a seeded patient-level 70/15/15 train/validation/test split (seed 42), rather than preserving an official source Train/Test assignment. The script groups rows by `Patient_num` and asserts that patient IDs do not overlap between splits.

The exact patient counts per split are not included in the saved run artifacts. Before external submission, retain the preparation log or generate a split manifest with patient counts. Confirm with the assessment contact that this dataset and split protocol are acceptable.

## Training provenance caveat

The saved history records 15 epochs and a best checkpoint at epoch 8. The current tracked `src/deepecho/train.py` does not fully match every training detail stated in the earlier two-page PDF (for example, scheduler/early-stopping and augmentation details). Do not claim exact code-level reproducibility until the exact training script used for this saved checkpoint is archived and reconciled with the repository version. The checkpoint and history are retained in Google Drive.

## ONNX export and parity

The ONNX model was exported and the saved validation output reported parity passed with maximum absolute logit error **1.689301e-06**. Keep `deepecho.onnx` and `deepecho.onnx.data` together; the ONNX export uses external tensor data.

## Runtime benchmark (measured)

A subsequent benchmark was run with PyTorch on CUDA (Colab T4) and ONNX Runtime on CPU (`CPUExecutionProvider`). It used 30 warm-up iterations and 100 timed iterations at 224 × 224.

| Batch | PyTorch CUDA mean ms/batch | PyTorch CUDA images/s | ONNX CPU mean ms/batch | ONNX CPU images/s | Max abs logit error |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.036 | 329.43 | 38.536 | 25.95 | 1.91e-06 |
| 8 | 8.770 | 912.16 | 297.748 | 26.87 | 4.77e-06 |
| 32 | 25.505 | 1254.68 | 1179.317 | 27.13 | 9.06e-06 |

**Interpretation:** these are different-device measurements (GPU versus CPU), not a controlled same-device speed comparison. Do not describe the ratios as an ONNX speedup or slowdown. A fair runtime comparison requires PyTorch and ONNX Runtime on the same device, with matching precision and input conditions.

## Remaining limitations

- TensorRT was not built or benchmarked; it remains optional/pending.
- Assessment dataset approval and exact expected split protocol must be confirmed.
- The current repository training implementation must be reconciled with the exact script/configuration that generated the saved checkpoint.
- External-cohort validation, calibration, robustness analysis and clinical validation have not been performed.

This is a research/engineering prototype, not a medical device. It must not be used for diagnosis, screening, triage or clinical decision-making.
