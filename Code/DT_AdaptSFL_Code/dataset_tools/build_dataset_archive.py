from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

EXPECTED = {
    "cifar-10-python.tar.gz": "c58f30108f718f92721af3b95e74349a",
    "cifar-100-python.tar.gz": "eb9058c3a382ffc7106e4002c42a8d85",
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data")
    parser.add_argument("--output", default="./CIFAR_10_100_Raw_Datasets.zip")
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output)
    files = []
    for filename, expected in EXPECTED.items():
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(path)
        actual = md5sum(path)
        if actual != expected:
            raise RuntimeError(f"MD5 mismatch: {filename}: {actual}")
        files.append(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.name)
    print(output.resolve())


if __name__ == "__main__":
    main()
