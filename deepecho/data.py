from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def validate_dataset(data_dir: str | Path) -> list[str]:
    root = Path(data_dir)
    required = ("train", "val", "test")
    for split in required:
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")
        classes = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        if not classes:
            raise ValueError(f"No class subdirectories found in {split_dir}")
        count = sum(1 for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if count == 0:
            raise ValueError(f"No supported images found in {split_dir}")
        if split == "train":
            train_classes = classes
    for split in ("val", "test"):
        classes = sorted(p.name for p in (root / split).iterdir() if p.is_dir())
        if classes != train_classes:
            raise ValueError(f"Class folders in {split} do not match train: {classes} != {train_classes}")
    return train_classes


def build_transforms(image_size: int = 224):
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(brightness=0.10, contrast=0.10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_loaders(data_dir: str | Path, image_size: int = 224, batch_size: int = 32,
                  num_workers: int = 2):
    classes = validate_dataset(data_dir)
    train_tf, eval_tf = build_transforms(image_size)
    root = Path(data_dir)
    datasets_by_split = {
        "train": datasets.ImageFolder(root / "train", transform=train_tf),
        "val": datasets.ImageFolder(root / "val", transform=eval_tf),
        "test": datasets.ImageFolder(root / "test", transform=eval_tf),
    }
    for split, ds in datasets_by_split.items():
        if ds.classes != classes:
            raise ValueError(f"Inconsistent class mapping for {split}")
    loaders = {
        split: DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                          num_workers=num_workers, pin_memory=True)
        for split, ds in datasets_by_split.items()
    }
    return loaders, classes, datasets_by_split["train"].class_to_idx


def main():
    parser = argparse.ArgumentParser(description="Validate DeepEcho dataset folders.")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    classes = validate_dataset(args.data_dir)
    print(f"Dataset layout OK. Classes ({len(classes)}): {classes}")


if __name__ == "__main__":
    main()
