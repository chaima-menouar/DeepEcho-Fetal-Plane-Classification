"""Audit an existing ImageFolder split against FETAL_PLANES_DB metadata.

Matches image stems to Image_name, then verifies patient IDs are disjoint across
train/val/test. Writes a CSV manifest and prints image/patient counts.
"""
from __future__ import annotations
import argparse, csv
from collections import defaultdict
from pathlib import Path

EXTS={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",required=True,help="Existing ImageFolder root with train/val/test")
    p.add_argument("--metadata-csv",required=True,help="Metadata CSV with Image_name and Patient_num; semicolon-delimited by default")
    p.add_argument("--output",default="reports/split_audit_manifest.csv")
    p.add_argument("--delimiter",default=";")
    a=p.parse_args()
    root=Path(a.data_root)
    with Path(a.metadata_csv).open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f,delimiter=a.delimiter))
    if not rows or not {"Image_name","Patient_num"}.issubset(rows[0]):
        raise ValueError("Metadata must contain Image_name and Patient_num columns.")
    lookup={}
    for r in rows:
        key=Path(r["Image_name"].strip()).stem
        patient=r["Patient_num"].strip()
        if key in lookup and lookup[key]!=patient:
            raise ValueError(f"Ambiguous metadata image stem: {key}")
        lookup[key]=patient
    split_patients=defaultdict(set)
    split_images=defaultdict(int)
    manifest=[]
    unmatched=[]
    for split in ("train","val","test"):
        folder=root/split
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing split directory: {folder}")
        for img in folder.rglob("*"):
            if img.is_file() and img.suffix.lower() in EXTS:
                stem=img.stem
                patient=lookup.get(stem)
                if patient is None:
                    unmatched.append(str(img))
                    continue
                label=img.parent.name
                split_patients[split].add(patient)
                split_images[split]+=1
                manifest.append({"split":split,"class":label,"image_file":str(img.relative_to(root)),
                                 "image_stem":stem,"patient_num":patient})
    if unmatched:
        raise RuntimeError(f"{len(unmatched)} split images did not match metadata; examples: {unmatched[:5]}")
    overlaps={}
    names=("train","val","test")
    for i,s1 in enumerate(names):
        for s2 in names[i+1:]:
            common=split_patients[s1]&split_patients[s2]
            overlaps[f"{s1}__{s2}"]=sorted(common)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["split","class","image_file","image_stem","patient_num"])
        w.writeheader(); w.writerows(manifest)
    print("Split audit:")
    for split in names:
        print(f"{split}: {split_images[split]} matched images; {len(split_patients[split])} patients")
    print("Patient overlaps:", {k:len(v) for k,v in overlaps.items()})
    if any(overlaps.values()):
        raise RuntimeError("Patient leakage detected. Do not report this split as patient-disjoint.")
    print("PASS: patient IDs are disjoint across train/val/test.")
    print("Manifest saved:",out.resolve())

if __name__=="__main__":
    main()
