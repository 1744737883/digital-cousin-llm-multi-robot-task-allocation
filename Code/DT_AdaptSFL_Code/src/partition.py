from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

import numpy as np


def iid_partition(labels: Sequence[int], n_clients: int, seed: int) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labels))
    chunks = np.array_split(indices, n_clients)
    return {i: np.asarray(chunk, dtype=np.int64) for i, chunk in enumerate(chunks)}


def dirichlet_partition(
    labels: Sequence[int], n_clients: int, alpha: float, seed: int, min_size: int = 10
) -> Dict[int, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    n_classes = len(classes)
    while True:
        client_indices: List[List[int]] = [[] for _ in range(n_clients)]
        for cls in classes:
            cls_idx = np.where(labels == cls)[0]
            rng.shuffle(cls_idx)
            proportions = rng.dirichlet(np.full(n_clients, alpha, dtype=np.float64))
            cuts = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
            for client_id, part in enumerate(np.split(cls_idx, cuts)):
                client_indices[client_id].extend(part.tolist())
        sizes = [len(x) for x in client_indices]
        if min(sizes) >= min_size:
            break
    result: Dict[int, np.ndarray] = {}
    for client_id, idx in enumerate(client_indices):
        arr = np.asarray(idx, dtype=np.int64)
        rng.shuffle(arr)
        result[client_id] = arr
    return result


def partition_summary(labels: Sequence[int], partitions: Dict[int, np.ndarray]) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    summary = {}
    for client_id, indices in partitions.items():
        counts = Counter(labels[indices].tolist())
        summary[str(client_id)] = {
            "num_samples": int(len(indices)),
            "class_counts": {str(k): int(v) for k, v in sorted(counts.items())},
        }
    return summary
