from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from deepecho.data import build_loaders
from deepecho.model import build_model
from deepecho.utils import save_json, set_seed


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


def main():
    p = argparse.ArgumentParser(description="Train the DeepEcho image classifier.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, classes, class_to_idx = build_loaders(
        args.data_dir, args.image_size, args.batch_size, args.num_workers
    )
    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    counts = torch.bincount(torch.tensor(loaders["train"].dataset.targets), minlength=len(classes)).float()
    class_weights = counts.sum() / (len(classes) * counts.clamp_min(1))
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_val, stale, history = float("inf"), 0, []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, optimizer, device, True)
        val_metrics = run_epoch(model, loaders["val"], criterion, None, device, False)
        scheduler.step(val_metrics["loss"])
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(row)
        if val_metrics["loss"] < best_val:
            best_val, stale = val_metrics["loss"], 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "class_to_idx": class_to_idx,
                "image_size": args.image_size,
                "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                "seed": args.seed,
                "epoch": epoch,
                "validation_loss": best_val,
            }, out / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break
    save_json({"history": history, "classes": classes, "seed": args.seed}, out / "history.json")
    save_json({"classes": classes, "class_to_idx": class_to_idx}, out / "classes.json")
    print(f"Best checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
