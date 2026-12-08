# DeepEcho — Fetal Ultrasound Plane Classification

A reproducible baseline for classifying fetal ultrasound images into anatomical-plane classes with transfer learning. The repository is designed to be dataset-agnostic: class names are discovered from the folder structure, and no dataset or pretrained weights are redistributed here.

> **Research prototype, not a medical device.** Predictions must not be used for diagnosis, screening, triage, or clinical decision-making. Validate externally and obtain appropriate clinical/regulatory review before any clinical use.

## What is included

- Dataset layout checks and deterministic preprocessing
- Transfer-learning classifier (ResNet-18 by default)
- Training with AdamW optimization and best-validation checkpoint saving
- Test evaluation: accuracy, macro precision/recall/F1, confusion matrix and per-class report
- ONNX export with dynamic batch dimension
- Optional TensorRT engine build and inference scripts
- Reproducibility configuration and GitHub Actions smoke checks

## 1. Environment

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For GPU training, install the PyTorch build matching your CUDA version using the official PyTorch selector before installing the remaining requirements.

## 2. Dataset

Place your licensed dataset outside version control (the data directory is git-ignored):

```text
data/
  train/
    Plane_A/
    Plane_B/
    Plane_C/
  val/
    Plane_A/
    Plane_B/
    Plane_C/
  test/
    Plane_A/
    Plane_B/
    Plane_C/
```

Use one subdirectory per class and image files inside each class directory. The class-folder names must match across splits. Keep patient/study-level separation between train, validation and test to reduce leakage. Do not commit identifiable patient data or protected health information.

Validate the layout:

```bash
python -m deepecho.data --data-dir data
```

## 3. Train

```bash
python -m deepecho.train --data-dir data --output-dir artifacts --epochs 30 --batch-size 32 --image-size 224
```

The best validation checkpoint, class mapping and training history are saved under `artifacts/`. Training uses ImageNet normalization and train-only augmentation. The default backbone is ResNet-18.

## 4. Evaluate

```bash
python -m deepecho.evaluate --data-dir data --checkpoint artifacts/best.pt --split test --output-dir reports
```

The script writes a JSON metrics file, a text classification report and a confusion-matrix PNG. A saved experiment summary is available in `results/EXPERIMENT_SUMMARY.md`; its dataset and reproducibility caveats must be read before citing the metrics.

## 5. Export ONNX

```bash
python -m deepecho.export_onnx --checkpoint artifacts/best.pt --output artifacts/deepecho.onnx --image-size 224
```

The exported model accepts RGB float tensors shaped `[N, 3, 224, 224]`, normalized with ImageNet mean/std, and returns class logits shaped `[N, num_classes]`.

Optional ONNX validation:

```bash
python -m pip install onnx onnxruntime
python -m deepecho.validate_onnx --onnx artifacts/deepecho.onnx --checkpoint artifacts/best.pt
```

## 6. TensorRT (optional, NVIDIA platform)

TensorRT is an optional deployment dependency and is not installed by the standard requirements file. On a compatible NVIDIA machine with TensorRT Python bindings:

```bash
python -m deepecho.build_tensorrt --onnx artifacts/deepecho.onnx --engine artifacts/deepecho.engine --precision fp16
python -m deepecho.infer_tensorrt --engine artifacts/deepecho.engine --image path/to/image.png --classes artifacts/classes.json
```

The engine build script supports FP32 and FP16. FP16 requires hardware support. TensorRT engines are generally tied to the target platform, GPU architecture and TensorRT/CUDA versions; build the engine on the deployment target.

## Configuration and reproducibility

All scripts expose CLI options; run `--help`. Set `--seed` to control Python, NumPy and PyTorch random seeds. For meaningful evaluation, preserve a patient-level split, document dataset provenance/licensing, report class counts and confidence intervals, and test on an independent external cohort.

## Repository structure

```text
deepecho/             reusable training, evaluation and deployment modules
scripts/              convenience entry points
tests/                lightweight unit tests
.github/workflows/    CI smoke tests
reports/              generated evaluation outputs (not committed)
artifacts/            generated model files (not committed)
data/                 local dataset (not committed)
```

## Limitations

- This is a baseline implementation; no dataset is included.
- Model quality, calibration, robustness and clinical validity have not been established.
- Ultrasound acquisition devices, gestational age, operators, image quality and site shifts may affect performance.
- Do not interpret softmax scores as calibrated clinical probabilities.
- ONNX/TensorRT parity should be checked on the target hardware before deployment.

## License

Choose and add a license appropriate to your project and dataset obligations before distributing the repository.