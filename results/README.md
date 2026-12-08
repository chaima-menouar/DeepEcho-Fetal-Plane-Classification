# Experimental results

This folder contains public, non-identifying summaries of the saved run. Raw ultrasound images, dataset archives, patient metadata and trained weight files are intentionally not committed.

## Saved run

- Test set: 1,898 images across six classes.
- Accuracy: 95.47%.
- Macro precision / recall / F1: 94.02% / 95.86% / 94.88%.
- Training history: 15 recorded epochs; best checkpoint epoch: 8.
- ONNX parity: passed; saved validation maximum absolute logit error: 1.689301e-06.

See [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md) for per-class metrics, split provenance, runtime caveats and remaining limitations. See [runtime_comparison.md](runtime_comparison.md) and [runtime_comparison_final.csv](runtime_comparison_final.csv) for the measured benchmark.

## Artifact storage

The checkpoint, class mapping, training history, ONNX model and external ONNX data file are retained in the private Google Drive folder `DeepEcho_results/artifacts`. Evaluation outputs and benchmark CSVs are in `DeepEcho_results/reports`. The Colab training notebook is versioned at `notebooks/DeepEcho_Training_Pipeline.ipynb`.

The two ONNX files (`deepecho.onnx` and `deepecho.onnx.data`) must be kept together. Do not commit the dataset, raw ultrasound images, patient-identifiable information or model weights unless licensing and assessment instructions explicitly permit redistribution.

## Important caveats

The inspected metadata had no `Train` column, so the run used a seeded patient-level 70/15/15 split (seed 42), not an official source Train/Test split. Confirm the assessment dataset and split requirements. The current tracked training module does not fully match all training details in the earlier PDF; reconcile the exact run script before claiming exact reproducibility.

The final runtime benchmark compares PyTorch CUDA with ONNX Runtime CPU, so it is not a same-device speed comparison. TensorRT has not been built or validated. This is a research prototype, not a medical device.
