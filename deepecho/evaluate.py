from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import datasets

from deepecho.data import build_transforms
from deepecho.model import load_checkpoint
from deepecho.utils import save_json


def main():
    p = argparse.ArgumentParser(description="Evaluate a trained DeepEcho checkpoint.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--checkpoint", default="artifacts/best.pt")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--output-dir", default="reports")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, ckpt = load_checkpoint(args.checkpoint, device)
    _, eval_tf = build_transforms(ckpt.get("image_size", 224))
    ds = datasets.ImageFolder(Path(args.data_dir) / args.split, transform=eval_tf)
    if ds.classes != classes:
        raise ValueError(f"Dataset class order {ds.classes} differs from checkpoint {classes}")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    y_true, y_pred = [], []
    with torch.inference_mode():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu().numpy()
            y_pred.extend(pred.tolist())
            y_true.extend(y.numpy().tolist())

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"split": args.split, "samples": len(y_true), "classes": classes,
               "accuracy": float(accuracy), "macro_precision": float(precision),
               "macro_recall": float(recall), "macro_f1": float(f1),
               "checkpoint_epoch": ckpt.get("epoch")}
    save_json(metrics, out / f"{args.split}_metrics.json")
    (out / f"{args.split}_classification_report.txt").write_text(
        classification_report(y_true, y_pred, target_names=classes, zero_division=0),
        encoding="utf-8"
    )
    fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.8), max(5, len(classes) * 0.7)))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
           xticklabels=classes, yticklabels=classes, xlabel="Predicted", ylabel="True",
           title=f"{args.split.title()} confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(out / f"{args.split}_confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(metrics)


if __name__ == "__main__":
    main()
