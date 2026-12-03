from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

DATASETS = {
    "cifar10": {
        "url": "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz",
        "filename": "cifar-10-python.tar.gz",
        "md5": "c58f30108f718f92721af3b95e74349a",
        "folder": "cifar-10-batches-py",
    },
    "cifar100": {
        "url": "https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz",
        "filename": "cifar-100-python.tar.gz",
        "md5": "eb9058c3a382ffc7106e4002c42a8d85",
        "folder": "cifar-100-python",
    },
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(name: str, root: Path):
    item = DATASETS[name]
    root.mkdir(parents=True, exist_ok=True)
    archive = root / item["filename"]
    extracted = root / item["folder"]
    if extracted.exists():
        print(f"{name}: extracted directory exists: {extracted}")
        return
    if not archive.exists() or md5sum(archive) != item["md5"]:
        print(f"Downloading {name} from {item['url']}")
        request = urllib.request.Request(item["url"], headers={"User-Agent": "DT-AdaptSFL-dataset-preparation/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    actual = md5sum(archive)
    if actual != item["md5"]:
        raise RuntimeError(f"Checksum mismatch for {archive}: {actual}")
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(root, filter="data")
        except TypeError:
            tar.extractall(root)
    print(f"{name}: verified and extracted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    root = Path(args.root)
    for name in args.datasets:
        download_one(name, root)


if __name__ == "__main__":
    main()
