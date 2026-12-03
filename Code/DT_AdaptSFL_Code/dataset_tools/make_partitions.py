from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10, CIFAR100

from download_cifar import download_one
from partitioning import dirichlet_split, iid_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data")
    parser.add_argument("--output", default="./partitions")
    parser.add_argument("--clients", type=int, default=20)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--alpha", type=float, default=0.3)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    for name in ("cifar10", "cifar100"):
        download_one(name, root)
    datasets = {
        "cifar10": CIFAR10(str(root), train=True, download=False),
        "cifar100": CIFAR100(str(root), train=True, download=False),
    }
    tasks = [("cifar10", "iid"), ("cifar10", "dirichlet"), ("cifar100", "dirichlet")]
    for dataset_name, distribution in tasks:
        ds = datasets[dataset_name]
        labels = np.asarray(ds.targets, dtype=np.int64)
        for seed in args.seeds:
            if distribution == "iid":
                parts = iid_split(labels, args.clients, seed)
            else:
                parts = dirichlet_split(labels, args.clients, args.alpha, seed)
            folder = output / dataset_name / distribution
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"seed_{seed}.npz"
            np.savez_compressed(path, **{f"client_{k}": v for k, v in parts.items()})
            summary = {}
            for cid, indices in parts.items():
                class_counts = Counter(labels[indices].tolist())
                summary[str(cid)] = {
                    "num_samples": int(len(indices)),
                    "class_counts": {str(k): int(v) for k, v in sorted(class_counts.items())},
                }
            path.with_suffix(".json").write_text(json.dumps({
                "dataset": dataset_name,
                "distribution": distribution,
                "alpha": args.alpha if distribution == "dirichlet" else None,
                "clients": args.clients,
                "seed": seed,
                "train_samples": len(labels),
                "partitions": summary,
            }, indent=2), encoding="utf-8")
            print(path)


if __name__ == "__main__":
    main()
