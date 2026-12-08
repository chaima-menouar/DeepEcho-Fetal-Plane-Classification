# DeepEcho runbook and current execution status

## Current saved run

The saved Drive artifacts contain a ResNet-18 checkpoint, 15-epoch history, class map, held-out test report and ONNX export. Test set: 1,898 images; accuracy 95.47%; macro F1 94.88%. The ONNX parity output reports a maximum absolute logit error of 1.689301e-06.

The inspected metadata was a `no_train` CSV without a Train field. The preparation script therefore used seeded patient-level 70/15/15 train/validation/test splitting (seed 42). Do not describe this as preserving an official source Train/Test partition. Confirm that this split protocol is accepted for the assessment.

## Full pipeline and hardware

The full pipeline requires the assessment-approved dataset and metadata, patient/study-level separation, training, held-out evaluation, ONNX parity validation and target-GPU TensorRT benchmarking. Standard GitHub-hosted runners are CPU machines and do not provide a general-purpose CUDA GPU for this workload.

## Local/Colab commands

From the repository root, install requirements and validate the prepared ImageFolder splits:

```bash
PYTHONPATH=src python -m deepecho.data --data-dir /path/to/splits
PYTHONPATH=src python -m deepecho.train --data-dir /path/to/splits --output-dir artifacts --epochs 30 --batch-size 32
PYTHONPATH=src python -m deepecho.evaluate --data-dir /path/to/splits --checkpoint artifacts/best.pt --split test --output-dir reports
PYTHONPATH=src python -m deepecho.export_onnx --checkpoint artifacts/best.pt --output artifacts/deepecho.onnx
PYTHONPATH=src python -m deepecho.validate_onnx --onnx artifacts/deepecho.onnx --checkpoint artifacts/best.pt
```

After installing ONNX Runtime, run the new measured PyTorch/ONNX Runtime benchmark on the same machine:

```bash
PYTHONPATH=src python -m deepecho.benchmark_runtime --checkpoint artifacts/best.pt --onnx artifacts/deepecho.onnx --device cuda --batch-sizes 1 8 32 --warmup 30 --iterations 100 --output results/runtime_comparison.csv
```

If CUDA is unavailable, use `--device cpu`. The script records mean, p50 and p95 batch latency, throughput and maximum absolute logit error. Do not compare measurements made on different hardware as if they were a controlled speed comparison.

TensorRT requires matching NVIDIA TensorRT/CUDA bindings and a compatible NVIDIA GPU. Build and benchmark the engine on the intended deployment target; the engine is hardware-specific.

## Reporting integrity

Do not invent latency, TensorRT, patient counts or class counts. Record the dataset version, split policy, seed, hardware, software versions, image size, batch size, warm-up and timed iterations. Keep identifiable patient data, archives and model artifacts out of Git unless licensing and assessment instructions explicitly permit redistribution.

## Safety

This is a research/engineering prototype, not a medical device. It is not intended for diagnosis, screening, triage or clinical decision-making.
