"""Convert FETAL_PLANES_DB flat Images + metadata CSV into ImageFolder splits.

Preserves the source paper's patient-disjoint Train/Test split. A validation
subset is created by holding out whole patients from the original training
patients. No images are uploaded to GitHub.
"""
from __future__ import annotations
import argparse, csv, random, shutil
from collections import defaultdict
from pathlib import Path

CLASSES={"fetal abdomen":"Fetal abdomen","fetal brain":"Fetal brain","fetal femur":"Fetal femur",
         "fetal thorax":"Fetal thorax","maternal cervix":"Maternal cervix","other":"Other"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",default="data/FETAL_PLANES_ZENODO")
    p.add_argument("--output-dir",default="data/splits")
    p.add_argument("--val-fraction",type=float,default=.15)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--copy",action="store_true",help="Copy images; default creates hardlinks where possible.")
    a=p.parse_args()
    if not 0 < a.val_fraction < 1:
        p.error("--val-fraction must be strictly between 0 and 1")
    root=Path(a.data_root); imgdir=root/"Images"
    csvs=list(root.glob("*.csv"))
    if not csvs: raise FileNotFoundError(f"No metadata CSV found in {root}")
    if not imgdir.is_dir(): raise FileNotFoundError(f"Missing {imgdir}")
    rows=list(csv.DictReader(csvs[0].open(encoding="utf-8-sig",newline=""),delimiter=";"))
    rows=[{(k or "").strip():(v or "").strip() for k,v in row.items()} for row in rows]
    required={"Image_name","Patient_num","Plane","Train"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Expected CSV columns {sorted(required)}; found {list(rows[0]) if rows else 'no rows'}")
    patients=defaultdict(list)
    for row in rows:
        plane=row["Plane"]
        # Source labels can include Fetal prefix; normalize to the six class names.
        label=plane.strip().casefold()
        if label not in CLASSES: raise ValueError(f"Unexpected Plane label: {plane}")
        row["_label"]=CLASSES[label]
        patients[row["Patient_num"]].append(row)
    train_patients=sorted({r["Patient_num"] for r in rows if r["Train"] in {"1","True","true"}})
    test_patients=sorted({r["Patient_num"] for r in rows if r["Train"] in {"0","False","false"}})
    overlap=set(train_patients) & set(test_patients)
    if overlap:
        raise ValueError(f"Patient IDs occur in both source Train and Test partitions: {sorted(overlap)[:10]}")
    if len(train_patients) < 2:
        raise ValueError("At least two source-training patients are required to create train and validation splits.")
    rng=random.Random(a.seed); rng.shuffle(train_patients)
    n_val=min(len(train_patients)-1, max(1,round(len(train_patients)*a.val_fraction)))
    val_patients=set(train_patients[:n_val]); train_patients=set(train_patients[n_val:])
    splits={"train":train_patients,"val":val_patients,"test":set(test_patients)}
    if not splits["test"]:
        raise ValueError("The metadata contains no patients assigned to the source Test partition.")
    out=Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}. Choose a fresh --output-dir to avoid mixing old and new splits.")
    counts=defaultdict(int); missing=[]
    for split,ids in splits.items():
        for patient in ids:
            for row in patients[patient]:
                name=row["Image_name"]
                candidates=[imgdir/name, imgdir/(name+".png")]
                src=next((x for x in candidates if x.is_file()),None)
                if src is None: missing.append(name); continue
                dst=out/split/row["_label"]/(src.stem+".png")
                dst.parent.mkdir(parents=True,exist_ok=True)
                if dst.exists(): continue
                if a.copy: shutil.copy2(src,dst)
                else:
                    try: dst.hardlink_to(src)
                    except OSError: shutil.copy2(src,dst)
                counts[(split,row["_label"])]+=1
    if missing: raise RuntimeError(f"{len(missing)} images missing; examples: {missing[:10]}")
    print("Patient-disjoint splits prepared.")
    for k,v in sorted(counts.items()): print(f"{k[0]:5s} | {k[1]:18s} | {v}")
    print(f"Output: {out.resolve()}")

if __name__=="__main__": main()
