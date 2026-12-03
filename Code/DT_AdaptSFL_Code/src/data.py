from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .partition import dirichlet_partition, iid_partition, partition_summary

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def load_cifar(dataset_name: str, root: str | Path, download: bool = True):
    name = dataset_name.lower().replace("-", "")
    if name not in {"cifar10", "cifar100"}:
        raise ValueError(dataset_name)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    train_set = cls(root=str(root), train=True, download=download, transform=train_tf)
    test_set = cls(root=str(root), train=False, download=download, transform=test_tf)
    return train_set, test_set


def get_targets(dataset) -> np.ndarray:
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets, dtype=np.int64)
    raise AttributeError("Dataset does not expose targets")


def make_partitions(
    train_set,
    n_clients: int,
    distribution: str,
    seed: int,
    alpha: float = 0.3,
    min_size: int = 10,
) -> Dict[int, np.ndarray]:
    labels = get_targets(train_set)
    if distribution.lower() == "iid":
        return iid_partition(labels, n_clients, seed)
    if distribution.lower() in {"noniid", "non-iid", "dirichlet"}:
        return dirichlet_partition(labels, n_clients, alpha, seed, min_size)
    raise ValueError(distribution)


def save_partitions(
    train_set, partitions: Dict[int, np.ndarray], output_path: str | Path, metadata: dict
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"client_{k}": v for k, v in partitions.items()}
    np.savez_compressed(output_path, **arrays)
    summary = partition_summary(get_targets(train_set), partitions)
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(
        json.dumps({**metadata, "clients": summary}, indent=2), encoding="utf-8"
    )


def client_loaders(
    train_set,
    partitions: Dict[int, np.ndarray],
    batch_size: int,
    workers: int = 2,
) -> Dict[int, DataLoader]:
    loaders = {}
    for client_id, indices in partitions.items():
        subset = Subset(train_set, indices.tolist())
        loaders[client_id] = DataLoader(
            subset, batch_size=batch_size, shuffle=True, drop_last=False,
            num_workers=workers, pin_memory=torch.cuda.is_available(),
        )
    return loaders


def evaluate(model, test_set, device: torch.device, batch_size: int = 512) -> Tuple[float, float]:
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += float(criterion(logits, y).item())
            correct += int((logits.argmax(1) == y).sum().item())
            total += int(y.numel())
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)
