from __future__ import annotations

import numpy as np


def iid_split(labels, n_clients, seed):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labels))
    return {i: np.asarray(x, dtype=np.int64) for i, x in enumerate(np.array_split(indices, n_clients))}


def dirichlet_split(labels, n_clients, alpha, seed, min_size=10):
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    while True:
        result = [[] for _ in range(n_clients)]
        for cls in classes:
            ids = np.where(labels == cls)[0]
            rng.shuffle(ids)
            proportions = rng.dirichlet(np.full(n_clients, alpha))
            cuts = (np.cumsum(proportions) * len(ids)).astype(int)[:-1]
            for cid, part in enumerate(np.split(ids, cuts)):
                result[cid].extend(part.tolist())
        if min(len(x) for x in result) >= min_size:
            break
    out = {}
    for cid, ids in enumerate(result):
        ids = np.asarray(ids, dtype=np.int64)
        rng.shuffle(ids)
        out[cid] = ids
    return out
