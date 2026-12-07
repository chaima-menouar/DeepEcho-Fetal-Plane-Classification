# DeepEcho runbook and current execution status

## What can run automatically in GitHub

Every push and pull request runs syntax checks and the lightweight test suite through GitHub Actions. Standard GitHub-hosted runners are CPU machines; they do not provide a general-purpose CUDA GPU for this training workload.

## Full training workflow

The full pipeline requires:
1. The assessment-approved dataset and its metadata.
2. A CUDA-capable NVIDIA environment for practical model training and TensorRT.
3. A verified patient/study-level split, with no patient overlap between train, validation and test.
4. Execution of training, held-out evaluation, ONNX parity validation and target-GPU TensorRT benchmarking.

The Google Drive archive previously referenced in the project is not available to GitHub Actions by its Drive file ID unless it is made accessible through an authenticated integration or placed at an authorized download endpoint. Do not put Google Drive credentials or access tokens in source code.

## Local/Colab commands

Install requirements and inspect the dataset layout first. For a verified ImageFolder dataset:

```bash
PYTHONPATH=src python -m deepecho.data --data-dir /path/to/splits
PYTHONPATH=src python -m deepecho.train --data-dir /path/to/splits --output-dir artifacts --epochs 30 --batch-size 32
PYTHONPATH=src python -m deepecho.evaluate --data-dir /path/to/splits --checkpoint artifacts/best.pt --split test --output-dir reports
PYTHONPATH=src python -m deepecho.export_onnx --checkpoint artifacts/best.pt --output artifacts/deepecho.onnx
PYTHONPATH=src python -m deepecho.validate_onnx --onnx artifacts/deepecho.onnx --checkpoint artifacts/best.pt
```

TensorRT scripts require NVIDIA TensorRT Python bindings and a compatible NVIDIA GPU. Build and benchmark on the target deployment platform.

## Reporting integrity

No accuracy, F1, latency, model checkpoint or TensorRT speedup should be reported until the corresponding command has run successfully on the approved dataset. Keep generated patient data, archives and model artifacts out of Git unless the dataset license and assessment instructions explicitly permit redistribution.

## Safety

This is a research/engineering prototype, not a medical device. It is not intended for diagnosis or clinical decision-making.
