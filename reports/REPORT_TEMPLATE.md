# DeepEcho — Fetal Standard-Plane Recognition

## Problem and dataset
FETAL_PLANES_DB (Burgos-Artizzu et al., 2020), approximately 12,400 ultrasound images across six classes. Record the exact archive version, metadata integrity checks and any exclusions.

## Split strategy
Describe the original patient-level Train/Test partition and the patient-disjoint validation subset drawn only from the source training patients. Include patient and image counts for each split and verify zero patient overlap.

## Model and training
Describe the selected architecture, pretrained weights, optimizer, learning rate, batch size, epochs, image preprocessing, augmentations, class-imbalance strategy, early stopping and random seed. Explain alternatives tried only when supported by experiment logs.

## Held-out results

| Runtime | Accuracy | Macro precision | Macro recall | Macro F1 | Latency (ms/image) |
|---|---:|---:|---:|---:|---:|
| PyTorch | — | — | — | — | — |
| ONNX Runtime | — | — | — | — | — |
| TensorRT | — | — | — | — | — |

Replace every dash only with a measured result. Report hardware, warm-up, batch size, repetitions and timing method.

## Failure analysis
Use the confusion matrix and per-class metrics to identify observed errors. Do not speculate as if an untested failure mode were observed.

## Export and output agreement
Record ONNX export details, maximum absolute/relative logit error, TensorRT precision, engine build environment and measured agreement. If TensorRT cannot be built on the available runtime, explain the exact environment limitation.

## Next steps and limitations
Discuss external validation, calibration, site/device shift and live-video integration as future work. This research prototype is not a medical device and is not for clinical decision-making.
