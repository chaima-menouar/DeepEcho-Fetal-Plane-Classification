from pathlib import Path

from PIL import Image

from deepecho.data import validate_dataset


def test_validate_dataset(tmp_path: Path):
    for split in ("train", "val", "test"):
        for cls in ("Plane_A", "Plane_B"):
            folder = tmp_path / split / cls
            folder.mkdir(parents=True)
            Image.new("RGB", (16, 16)).save(folder / "sample.png")
    assert validate_dataset(tmp_path) == ["Plane_A", "Plane_B"]
