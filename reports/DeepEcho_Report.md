# DeepEcho — Fetal Standard-Plane Recognition

**Status:** research prototype; not a medical device.

## Problem and dataset
Six-class classification of fetal ultrasound still images: Fetal abdomen, Fetal brain, Fetal femur, Fetal thorax, Maternal cervix, and Other. The inspected metadata screenshot shows a `no_train` CSV without a `Train` field. The preparation script therefore uses a seeded patient-level 70/15/15 train/validation/test split (seed 42), not an official source Train/Test field. The held-out test set contains 1,898 images. Patient counts and exact train/validation image counts were not retained in the inspected artifacts and are not invented here.

## Model and training
ResNet-18 with ImageNet-pretrained weights; 224×224 RGB inputs with ImageNet normalization. Training used random horizontal flips, rotations up to 8°, brightness/contrast jitter, class-weighted cross-entropy, AdamW (learning rate 1e-4, weight decay 1e-4), batch size 32, ReduceLROnPlateau and early stopping (patience 7), seed 42. The saved history contains 15 epochs. The best checkpoint is epoch 8 (validation loss 0.1584; validation accuracy 95.14%).

## Held-out test results
| Metric | Result |
|---|---:|
| Accuracy | 95.47% |
| Macro precision | 94.02% |
| Macro recall | 95.86% |
| Macro F1 | 94.88% |
| Test images | 1,898 |

Per-class F1: abdomen 0.92; brain 0.99; femur 0.90; thorax 0.94; maternal cervix 1.00; Other 0.93. Fetal femur has the lowest precision (0.86); Other has the lowest recall (0.91).

## Failure analysis
The saved confusion matrix and per-class report are retained in Google Drive. The per-class metrics identify Fetal femur precision and Other recall as the clearest areas for further review. No case-level examples or causal failure labels were available, so no cause is asserted.

## Export and output agreement
The checkpoint was exported to ONNX with a dynamic batch dimension and six output classes. The saved Colab output reports ONNX parity passed with maximum absolute error 1.689301e-06. The repository validation script compares PyTorch CPU with ONNX Runtime CPU. No measured latency table or TensorRT engine was present in the inspected Drive folder; therefore no runtime speedup is claimed. TensorRT build and target-GPU benchmarking remain pending.

## Limitations and next steps
The split is patient-level but is a seeded 70/15/15 split from the no_train metadata, not an official source Train/Test split. Confirm that this split protocol is acceptable for the assessment. Record patient and class counts per split; run warm-up and repeated PyTorch/ONNX Runtime latency measurements on the same hardware and batch size; build and validate TensorRT on the target NVIDIA platform; and evaluate calibration and an independent external cohort. This prototype must not be used for diagnosis or clinical decision-making.

AI assistance was used in project development and report preparation. The candidate should review and be able to explain all submitted code.
