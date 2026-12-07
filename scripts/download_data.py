"""Download the public FETAL_PLANES_DB archive from Zenodo."""
from __future__ import annotations
import argparse, hashlib, urllib.request, zipfile
from pathlib import Path

URL = "https://zenodo.org/records/3904280/files/FETAL_PLANES_ZENODO.zip?download=1"
EXPECTED_MD5 = "2a5fcc2cefb789bcc0f6c1f73e0ea43f"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",default="data")
    p.add_argument("--keep-archive",action="store_true")
    a=p.parse_args()
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=True)
    archive=root/"FETAL_PLANES_ZENODO.zip"
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL,archive)
    md5=hashlib.md5()
    with archive.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): md5.update(chunk)
    if md5.hexdigest()!=EXPECTED_MD5:
        raise RuntimeError(f"MD5 mismatch: got {md5.hexdigest()}, expected {EXPECTED_MD5}")
    print("Checksum OK; extracting archive...")
    with zipfile.ZipFile(archive) as z:
        base=root.resolve()
        for member in z.infolist():
            target=(root/member.filename).resolve()
            if base not in target.parents and target!=base:
                raise RuntimeError(f"Unsafe archive path: {member.filename}")
        z.extractall(root)
    if not a.keep_archive: archive.unlink()
    print(f"Dataset extracted under {root.resolve()}")

if __name__=="__main__": main()
