"""Dataset validation helpers for ImageFolder splits."""
import argparse
from pathlib import Path
from torchvision.datasets import ImageFolder

def inspect(data_dir):
    root=Path(data_dir)
    splits={}
    for split in ("train","val","test"):
        path=root/split
        if not path.is_dir(): raise FileNotFoundError(f"Missing split directory: {path}")
        ds=ImageFolder(path)
        if not ds.samples: raise ValueError(f"No images found in {path}")
        splits[split]=ds
    classes=splits["train"].classes
    for name,ds in splits.items():
        if ds.classes != classes: raise ValueError(f"Class mismatch in {name}: {ds.classes} vs {classes}")
        print(f"{name}: {len(ds)} images; classes={dict(zip(ds.classes,[sum(1 for _,y in ds.samples if y==i) for i in range(len(ds.classes))]))}")
    return classes

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",required=True)
    a=p.parse_args()
    classes=inspect(a.data_dir)
    print("Validated classes:",classes)
if __name__=="__main__": main()
