"""Convert FETAL_PLANES_DB Images + metadata CSV into patient-disjoint ImageFolder splits.

If metadata includes Train, preserve its patient-level Train/Test assignment and
hold out validation patients from Train. If Train is absent (as in the supplied
*_no_train.csv), create seeded patient-level 70/15/15 train/val/test splits.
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
    if not 0 < a.val_fraction < 1: p.error("--val-fraction must be strictly between 0 and 1")
    root=Path(a.data_root); imgdir=root/"Images"
    csvs=list(root.glob("*.csv"))
    if not csvs: raise FileNotFoundError(f"No metadata CSV found in {root}")
    if not imgdir.is_dir(): raise FileNotFoundError(f"Missing {imgdir}")
    with csvs[0].open(encoding="utf-8-sig",newline="") as fh:
        rows=list(csv.DictReader(fh,delimiter=";"))
    rows=[{(k or "").strip():(v or "").strip() for k,v in row.items()} for row in rows]
    required={"Image_name","Patient_num","Plane"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Expected CSV columns at least {sorted(required)}; found {list(rows[0]) if rows else 'no rows'}")
    patients=defaultdict(list)
    for row in rows:
        label=row["Plane"].strip().casefold()
        if label not in CLASSES: raise ValueError(f"Unexpected Plane label: {row['Plane']}")
        row["_label"]=CLASSES[label]
        patients[row["Patient_num"]].append(row)
    rng=random.Random(a.seed)
    if "Train" in rows[0]:
        train_ids=sorted({r["Patient_num"] for r in rows if r["Train"] in {"1","True","true"}})
        test_ids=sorted({r["Patient_num"] for r in rows if r["Train"] in {"0","False","false"}})
        if set(train_ids)&set(test_ids): raise ValueError("Patient IDs overlap source Train and Test partitions.")
        if len(train_ids)<2 or not test_ids: raise ValueError("Source Train/Test patient partitions are insufficient.")
        rng.shuffle(train_ids)
        n_val=min(len(train_ids)-1,max(1,round(len(train_ids)*a.val_fraction)))
        splits={"train":set(train_ids[n_val:]),"val":set(train_ids[:n_val]),"test":set(test_ids)}
        print("Using metadata-provided patient Train/Test assignment.")
    else:
        ids=sorted(patients)
        if len(ids)<3: raise ValueError("At least three patients are required.")
        rng.shuffle(ids)
        n_test=max(1,round(len(ids)*.15)); n_val=max(1,round(len(ids)*a.val_fraction))
        if n_test+n_val>=len(ids): n_test=1; n_val=1
        splits={"test":set(ids[:n_test]),"val":set(ids[n_test:n_test+n_val]),"train":set(ids[n_test+n_val:])}
        print("WARNING: no Train column in metadata; using seeded patient-level 70/15/15 split. This is not an official source split.")
    assert not (splits["train"]&splits["val"] or splits["train"]&splits["test"] or splits["val"]&splits["test"])
    out=Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}. Choose a fresh --output-dir.")
    counts=defaultdict(int); missing=[]
    for split,ids in splits.items():
        for patient in ids:
            for row in patients[patient]:
                name=row["Image_name"]
                candidates=[imgdir/name,imgdir/(name+".png")]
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
